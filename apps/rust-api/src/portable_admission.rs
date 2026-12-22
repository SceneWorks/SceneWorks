//! Freeze the server-authorized model closure before a job enters the queue.
//!
//! The persisted binding contains logical slots, immutable source identities and content hashes.
//! Paths and credentials are used only while capturing a local source or querying pinned metadata;
//! they never enter the portable job binding or its authored-options projection.

use crate::error::ApiError;
use crate::portable_routes::{SelectedRouteSource, SelectedSourceLocation};
use crate::AppState;
use sceneworks_core::contracts::{JobStatus, JobType, JsonObject};
use sceneworks_core::jobs_store::PortableClaimSet;
#[cfg(test)]
use sceneworks_core::model_artifacts::artifact_selection::selected_portable_model_artifact_closure;
use sceneworks_core::model_artifacts::artifact_selection::{
    admitted_runtime_variant, is_co_requisite_download, is_supported_model_download,
    safe_download_dir, selected_portable_model_artifact_closure_resolved,
};
use sceneworks_core::model_artifacts::portable_binding::{
    canonical_authored_options_sha256, enumerate_portable_array_slots, portable_closure_sha256,
    registered_digest_member_claim_id, resolve_pinned_hf_files, PortableArtifactFile,
    PortableArtifactMember, PortableCheckpointPlan, PortableExpectedProvider, PortableJobBinding,
    PortableModelBinding, PortableRouteBinding, PortableSourceClaim, PortableSourceIdentity,
    PortableSourceProvenance,
};
use sceneworks_core::model_artifacts::{
    confine_artifact_path, ArtifactIdentity, ArtifactMemberRole, ModelArtifactResolver,
};
use sceneworks_core::resolved_options::{RouteField, RouteOptionFacts, TrainingRouteFacts};
use sceneworks_core::verification_progress::{
    note_verified_without_reading, with_verification_progress,
};
use sceneworks_core::verified_source_cache::{SourceVerification, VerifiedSourceCache};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Worker-private, path-free request to prove an app-managed utility source. The API retains the
/// source only briefly; a worker independently finds the same exact closure under its own roots.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PortableSourceChallenge {
    pub(crate) id: String,
    pub(crate) source_id: String,
    pub(crate) files: Vec<PortableArtifactFile>,
    #[serde(skip)]
    pub(crate) expires_at: Option<Instant>,
    #[serde(skip)]
    pub(crate) proved_worker_ids: BTreeSet<String>,
    /// Workers that finished their attempt at this challenge, proved or not, so an admission
    /// waiting on it stops as soon as every asked worker has answered.
    #[serde(skip)]
    pub(crate) answered_worker_ids: BTreeSet<String>,
    #[serde(skip)]
    pub(crate) allowed_worker_ids: BTreeSet<String>,
}

const SOURCE_CHALLENGE_TIMEOUT: Duration = Duration::from_secs(3 * 60);

const SOURCE_CAPTURE_TIMEOUT_MESSAGE: &str = "Model-file verification timed out. Check that the model library is reachable, then retry Generate.";

/// A worker's on-demand source proof did not arrive within [`SOURCE_CHALLENGE_TIMEOUT`].
pub(crate) fn source_capture_timeout() -> ApiError {
    incomplete(SOURCE_CAPTURE_TIMEOUT_MESSAGE)
}

/// The error a verification that finished after its request answered records on its job
/// (SW-7527). The job already exists there, so a timeout asks for a retry of the job rather than
/// a new Generate; every other error is the verification's own.
pub(crate) fn background_verification_error(error: ApiError) -> ApiError {
    if error.detail == SOURCE_CAPTURE_TIMEOUT_MESSAGE {
        incomplete(
            "Model-file verification timed out, so this job failed. Check that the model library \
             is reachable, then retry the job.",
        )
    } else {
        error
    }
}

/// Preserve authored syntax for omission-sensitive source choices, then bind execution choices
/// only from the shared resolver's owner-issued effective request.
pub(crate) fn route_option_facts(
    job_type: &JobType,
    payload: &JsonObject,
) -> Result<(RouteOptionFacts, RouteOptionFacts), ApiError> {
    let authored = RouteOptionFacts::from_payload_syntax(payload);
    let Some(kind) = sceneworks_core::request_validation::kind_for_job(job_type) else {
        // Catalog and converter probes do not have a generation option contract.
        return Ok((authored.clone(), authored));
    };
    let facts = sceneworks_core::request_validation::facts_for_job(job_type, payload);
    // A prompt-to-vector parent has no raster asset until its child completes. Its typed
    // creation route already validates an image-to-SVG request with this pending source; keep
    // the durable parent's authored absence while letting the shared resolver validate the
    // remaining vector controls for portable route selection.
    let pending_vector_parent = *job_type == JobType::VectorGenerate
        && payload.get("sourceAssetId").is_none_or(Value::is_null)
        && payload
            .get("workflow")
            .and_then(|workflow| workflow.get("kind"))
            .and_then(Value::as_str)
            == Some("create_from_prompt");
    let mut validation_payload =
        if matches!(job_type, JobType::LoraTrain | JobType::ControlTraining) {
            sceneworks_core::request_validation::trusted_training_plan_validation_view(payload)
        } else {
            payload.clone()
        };
    if pending_vector_parent {
        validation_payload.insert(
            "sourceAssetId".to_owned(),
            Value::String("workflow_pending_source".to_owned()),
        );
    }
    let effective =
        sceneworks_core::request_validation::resolve_request(kind, &validation_payload, &facts)
            .map_err(ApiError::from)?;
    let mut effective_payload = effective.as_payload().clone();
    if pending_vector_parent {
        effective_payload.remove("sourceAssetId");
    }
    Ok((
        authored.clone(),
        RouteOptionFacts::from_payload_syntax(&effective_payload).with_authored_presence(&authored),
    ))
}

/// Resolve the provider from server-owned route facts, never from an authored provider string.
/// Unknown or route-dependent providers remain unbound and cannot authorize exact replay.
fn expected_image_provider(
    job_type: &JobType,
    payload: &JsonObject,
    route_options: &RouteOptionFacts,
    entries: &[(String, &Value)],
    backend: &str,
    sources: &[SelectedRouteSource],
) -> Option<PortableExpectedProvider> {
    if !matches!(job_type, JobType::ImageGenerate | JobType::ImageEdit) {
        return None;
    }
    let (slot, entry) = entries
        .iter()
        .find(|(slot, _)| slot == "modelManifestEntry")?;
    let model_id = entry.get("id")?.as_str()?;
    let builtin = sceneworks_core::registry::builtin_model_spec(model_id)?;
    let strict_control = sources
        .iter()
        .any(|source| source.model_slot == *slot && source.component_id == "strict_control");
    let has_poses = matches!(route_options.poses, RouteField::Valid(count) if count > 0);
    let provider_id = if strict_control {
        if *job_type != JobType::ImageGenerate
            || payload.get("mode").and_then(Value::as_str) == Some("edit_image")
        {
            return None;
        }
        let trusted_entry = builtin.project(None);
        sceneworks_core::control_weights::default_control_weight_for_request_resolved(
            model_id,
            &trusted_entry,
            backend,
            has_poses,
            payload
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or_default(),
            match route_options.mlx_quantize {
                RouteField::Valid(bits) => Some(bits),
                _ => None,
            },
        )?
        .engine_id
    } else {
        match (model_id, job_type) {
            ("instantid_realvisxl", JobType::ImageGenerate)
                if matches!(backend, "candle" | "mlx") =>
            {
                "instantid"
            }
            ("pulid_flux_dev", JobType::ImageGenerate) if matches!(backend, "candle" | "mlx") => {
                "pulid_flux"
            }
            _ => {
                // A primary descriptor route is sufficient only for ordinary text-to-image.
                // Edit, reference and character lanes may select a different provider.
                if *job_type != JobType::ImageGenerate
                    || payload.get("mode").and_then(Value::as_str) != Some("text_to_image")
                    || payload
                        .get("referenceAssetId")
                        .and_then(Value::as_str)
                        .is_some_and(|value| !value.is_empty())
                    || payload
                        .get("referenceAssetIds")
                        .and_then(Value::as_array)
                        .is_some_and(|values| !values.is_empty())
                    || has_poses
                {
                    return None;
                }
                builtin.routes.get(backend)?.id.as_str()
            }
        }
    };
    Some(PortableExpectedProvider {
        model_slot: slot.clone(),
        model_id: model_id.to_owned(),
        operation: job_type.as_str().to_owned(),
        provider_id: provider_id.to_owned(),
    })
}

pub(crate) fn pending_portable_source_challenges(
    state: &AppState,
    worker_id: &str,
) -> Vec<PortableSourceChallenge> {
    let mut pending = state.portable_source_challenges.lock();
    let now = Instant::now();
    pending.retain(|_, challenge| challenge.expires_at.is_some_and(|until| until > now));
    pending
        .values()
        .filter(|challenge| challenge.allowed_worker_ids.contains(worker_id))
        .cloned()
        .collect()
}

fn route_has_local_utility_primary(job_type: &JobType, route: &PortableRouteBinding) -> bool {
    matches!(
        job_type,
        JobType::DatasetAnalysis | JobType::TrainingCaption
    ) && route.models.iter().any(|model| {
        model.slot == "modelManifestEntries/0"
            && model.members.iter().any(|member| {
                member.role == ArtifactMemberRole::Primary
                    && matches!(member.source, PortableSourceIdentity::Digest { .. })
            })
    })
}

async fn wait_for_utility_source_proof(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
    route: &PortableRouteBinding,
) -> Result<bool, ApiError> {
    let _capacity = state
        .portable_source_probe_slots
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            ApiError::service_unavailable(
                "source_proof_busy",
                "Local source proof capacity is busy; retry shortly",
            )
        })?;
    if !matches!(
        job_type,
        JobType::DatasetAnalysis | JobType::TrainingCaption
    ) {
        return Ok(false);
    }
    let Some(model) = route
        .models
        .iter()
        .find(|model| model.slot == "modelManifestEntries/0")
    else {
        return Ok(false);
    };
    let Some(member) = model.members.iter().find(|member| {
        member.role == ArtifactMemberRole::Primary
            && matches!(member.source, PortableSourceIdentity::Digest { .. })
    }) else {
        return Ok(false);
    };
    let source_id =
        registered_digest_member_claim_id(model, member, &Value::Object(payload.clone()))
            .map_err(|error| incomplete(error.to_string()))?;
    let challenge_id = uuid::Uuid::new_v4().to_string();
    // Ids only: the proof below matches against this process's authenticated in-memory claims,
    // so parsing every eligible worker's stored claim JSON here would be thrown away.
    let initial_ids = state
        .jobs_store
        .portable_source_claim_worker_ids_for_job_route(
            &route.backend,
            &route.platform,
            requested_gpu,
            state.settings.worker_timeout_seconds,
            job_type,
            payload,
        )
        .map_err(|error| incomplete(format!("worker source claims are unavailable: {error}")))?;
    let authenticated = state.authenticated_worker_claims.lock().await;
    let allowed_worker_ids = initial_ids
        .into_iter()
        .filter(|id| authenticated.contains_key(id))
        .collect::<BTreeSet<_>>();
    drop(authenticated);
    if allowed_worker_ids.is_empty() {
        return Ok(false);
    }
    state.portable_source_challenges.lock().insert(
        challenge_id.clone(),
        PortableSourceChallenge {
            id: challenge_id.clone(),
            source_id: source_id.clone(),
            files: member.files.clone(),
            expires_at: Some(Instant::now() + SOURCE_CHALLENGE_TIMEOUT),
            proved_worker_ids: BTreeSet::new(),
            answered_worker_ids: BTreeSet::new(),
            allowed_worker_ids,
        },
    );
    let deadline = Instant::now() + SOURCE_CHALLENGE_TIMEOUT;
    loop {
        let proved_workers = state
            .portable_source_challenges
            .lock()
            .get(&challenge_id)
            .map(|challenge| challenge.proved_worker_ids.clone())
            .unwrap_or_default();
        let eligible_ids = state
            .jobs_store
            .portable_source_claim_worker_ids_for_job_route(
                &route.backend,
                &route.platform,
                requested_gpu,
                state.settings.worker_timeout_seconds,
                job_type,
                payload,
            )
            .map_err(|error| {
                incomplete(format!("worker source claims are unavailable: {error}"))
            })?;
        let authenticated = state.authenticated_worker_claims.lock().await;
        let proof_matches = eligible_ids.iter().any(|worker_id| {
            proved_workers.contains(worker_id)
                && authenticated.get(worker_id).is_some_and(|record| {
                    record.seen_at.elapsed().as_secs() <= state.settings.worker_timeout_seconds
                        && replay_route_claims_match(route, payload, &record.claims).is_ok()
                })
        });
        drop(authenticated);
        if proof_matches {
            state
                .portable_source_challenges
                .lock()
                .remove(&challenge_id);
            return Ok(true);
        }
        if Instant::now() >= deadline {
            state
                .portable_source_challenges
                .lock()
                .remove(&challenge_id);
            return Ok(false);
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

/// The challenge `source_id` that asks a worker for one complete verification pass of its own
/// registered sources (hashing what its verdict store cannot vouch for), rather than for one named
/// source. The worker mirrors this string.
pub(crate) const FULL_INVENTORY_CHALLENGE_SOURCE: &str = "sceneworks:full-source-inventory";

/// After every asked worker has answered its challenge, the longest admission keeps retrying for
/// the two heartbeats that carry its published claims (workers heartbeat every 5–15 s). A worker
/// that stops heartbeating must not hold the request until the full challenge timeout.
const SOURCE_PROOF_ANSWER_GRACE: Duration = Duration::from_secs(45);

/// Sources one admission attempt could not prove from any live worker's advertisement, and the
/// authenticated workers eligible to verify them now.
///
/// Workers no longer hash sources at startup: their inventory advertises only what the host's
/// verdict store already proves. Whatever it cannot vouch for is verified here, when a job needs
/// it. A Digest source is challenged by its exact claim id and files; a route that needed
/// worker-advertised sources the API cannot name files for asks for one full verification pass.
#[derive(Default)]
pub(crate) struct SourceProofRequests {
    pending: std::sync::Mutex<PendingSourceProof>,
}

#[derive(Default)]
struct PendingSourceProof {
    sources: BTreeMap<String, Vec<PortableArtifactFile>>,
    full_inventory: bool,
    workers: BTreeSet<String>,
}

impl SourceProofRequests {
    fn lock(&self) -> std::sync::MutexGuard<'_, PendingSourceProof> {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn is_empty(&self) -> bool {
        let pending = self.lock();
        pending.workers.is_empty() || (pending.sources.is_empty() && !pending.full_inventory)
    }
}

/// Record that `backend:platform` needs `sources` (or a full pass), addressed to the authenticated
/// workers that route could use. A route with no such worker records nothing: there is nobody to ask.
#[allow(clippy::too_many_arguments)]
async fn record_source_proof_request(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
    backend: &str,
    platform: &str,
    requests: Option<&SourceProofRequests>,
    sources: Vec<(String, Vec<PortableArtifactFile>)>,
    full_inventory: bool,
) -> Result<(), ApiError> {
    let Some(requests) = requests else {
        return Ok(());
    };
    if sources.is_empty() && !full_inventory {
        return Ok(());
    }
    let eligible = state
        .jobs_store
        .portable_source_claim_worker_ids_for_job_route(
            backend,
            platform,
            requested_gpu,
            state.settings.worker_timeout_seconds,
            job_type,
            payload,
        )
        .map_err(|error| incomplete(format!("worker source claims are unavailable: {error}")))?;
    let authenticated = state.authenticated_worker_claims.lock().await;
    let workers = eligible
        .into_iter()
        .filter(|id| authenticated.contains_key(id))
        .collect::<Vec<_>>();
    drop(authenticated);
    if workers.is_empty() {
        return Ok(());
    }
    let mut pending = requests.lock();
    pending.workers.extend(workers);
    pending.sources.extend(sources);
    pending.full_inventory |= full_inventory;
    Ok(())
}

/// The Digest members of `route` that some worker's claim set lacks with their exact files.
///
/// Per worker, not across workers: a route binds only when ONE worker advertises its whole
/// closure, so two workers with complementary partial advertisements must still be challenged
/// for what each is missing. Every eligible worker receives the union.
fn unclaimed_digest_members(
    route: &PortableRouteBinding,
    payload: &JsonObject,
    claim_sets: &[PortableClaimSet],
) -> Vec<(String, Vec<PortableArtifactFile>)> {
    let value = Value::Object(payload.clone());
    let mut missing = Vec::new();
    for model in &route.models {
        for member in &model.members {
            if !matches!(member.source, PortableSourceIdentity::Digest { .. }) {
                continue;
            }
            let Ok(source_id) = registered_digest_member_claim_id(model, member, &value) else {
                continue;
            };
            let advertised_by = |claims: &PortableClaimSet| {
                claims.iter().any(|claim| {
                    claim.source_id == source_id
                        && claim.provenance == PortableSourceProvenance::OperatorOverride
                        && claim.files == member.files
                })
            };
            let some_worker_lacks_it =
                claim_sets.is_empty() || !claim_sets.iter().all(advertised_by);
            if some_worker_lacks_it && !missing.iter().any(|(id, _)| *id == source_id) {
                missing.push((source_id, member.files.clone()));
            }
        }
    }
    missing
}

fn is_incomplete_source_refusal(error: &ApiError) -> bool {
    error.code == Some("model_artifact_incomplete")
}

/// Post the recorded challenges; returns their ids and the workers asked.
fn issue_source_proof_challenges(
    state: &AppState,
    requests: &SourceProofRequests,
) -> (Vec<String>, BTreeSet<String>) {
    let pending = std::mem::take(&mut *requests.lock());
    let expires_at = Some(Instant::now() + SOURCE_CHALLENGE_TIMEOUT);
    let mut challenges = pending.sources.into_iter().collect::<Vec<_>>();
    if pending.full_inventory {
        challenges.push((FULL_INVENTORY_CHALLENGE_SOURCE.to_owned(), Vec::new()));
    }
    let mut store = state.portable_source_challenges.lock();
    let ids = challenges
        .into_iter()
        .map(|(source_id, files)| {
            let id = uuid::Uuid::new_v4().to_string();
            store.insert(
                id.clone(),
                PortableSourceChallenge {
                    id: id.clone(),
                    source_id,
                    files,
                    expires_at,
                    proved_worker_ids: BTreeSet::new(),
                    answered_worker_ids: BTreeSet::new(),
                    allowed_worker_ids: pending.workers.clone(),
                },
            );
            id
        })
        .collect();
    (ids, pending.workers)
}

/// How many keyed heartbeats each of `workers` has delivered so far.
async fn worker_heartbeat_counts(
    state: &AppState,
    workers: &BTreeSet<String>,
) -> BTreeMap<String, u64> {
    let authenticated = state.authenticated_worker_claims.lock().await;
    workers
        .iter()
        .map(|worker| {
            let count = authenticated
                .get(worker)
                .map_or(0, |record| record.heartbeats);
            (worker.clone(), count)
        })
        .collect()
}

/// Whether every worker has delivered two heartbeats since `baseline` was taken, so whatever it
/// published before answering has reached this API process.
///
/// One is not enough: a heartbeat can snapshot its claims before the proof finishes and still
/// arrive after the answer. A worker heartbeats sequentially, so the second heartbeat received
/// after the baseline was built after the first one returned — after the answer arrived, and so
/// after the claims the proof published before answering.
async fn workers_published_since(state: &AppState, baseline: &BTreeMap<String, u64>) -> bool {
    let authenticated = state.authenticated_worker_claims.lock().await;
    baseline.iter().all(|(worker, count)| {
        authenticated
            .get(worker)
            .is_some_and(|record| record.heartbeats >= count + 2)
    })
}

/// Whether every asked worker has answered every challenge in `ids`.
fn source_proof_challenges_answered(state: &AppState, ids: &[String]) -> bool {
    let store = state.portable_source_challenges.lock();
    ids.iter().all(|id| {
        store.get(id).is_none_or(|challenge| {
            challenge
                .allowed_worker_ids
                .is_subset(&challenge.answered_worker_ids)
        })
    })
}

fn retire_source_proof_challenges(state: &AppState, ids: &[String]) {
    let mut store = state.portable_source_challenges.lock();
    for id in ids {
        store.remove(id);
    }
}

#[cfg(test)]
use sceneworks_core::model_artifacts::portable_binding::portable_file_ledger_sha256;

const MAX_PINNED_METADATA_CACHE_ENTRIES: usize = 256;
const TRUSTED_PINNED_LEDGER_VERSION: u32 = 1;

/// The host's record of a pinned revision's file ledger as upstream reported it. Only a
/// successful upstream resolution writes one; it is the trust root admission compares an
/// installed copy's rehashed bytes against when upstream is not reachable.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct TrustedPinnedLedger {
    schema_version: u32,
    base_url: String,
    repo: String,
    revision: String,
    selectors: Vec<String>,
    files: Vec<PortableArtifactFile>,
}

fn trusted_pinned_ledger_key(
    base_url: &str,
    repo: &str,
    revision: &str,
    selectors: &[String],
) -> String {
    format!("{base_url}\0{repo}\0{revision}\0{}", selectors.join("\0"))
}

fn trusted_pinned_ledger_path(data_dir: &Path, key: &str) -> PathBuf {
    use sha2::Digest;
    let digest = sha2::Sha256::digest(key.as_bytes());
    data_dir
        .join("cache")
        .join("trusted-pinned-files")
        .join(format!("{digest:x}.json"))
}

/// The recorded files for exactly this request, or `None` when nothing usable is recorded (absent,
/// unreadable, another request's record, or files that are not a valid ledger).
fn read_trusted_pinned_ledger(
    path: &Path,
    request: &TrustedPinnedLedger,
) -> Option<Vec<PortableArtifactFile>> {
    let body = std::fs::read(path).ok()?;
    let recorded: TrustedPinnedLedger = serde_json::from_slice(&body).ok()?;
    let same_request = TrustedPinnedLedger {
        files: Vec::new(),
        ..recorded.clone()
    } == *request;
    let valid = !recorded.files.is_empty()
        && sceneworks_core::model_artifacts::portable_binding::portable_file_ledger_sha256(
            &recorded.files,
        )
        .is_ok();
    (same_request && valid).then_some(recorded.files)
}

/// Older Krea installs record their entire BF16 tier. The imported route needs the same
/// pinned sources with a single narrower selector for the transformer architecture config.
fn read_trusted_krea_companions(
    data_dir: &Path,
    request: &TrustedPinnedLedger,
) -> Option<Vec<PortableArtifactFile>> {
    let mut full = request.clone();
    let selector = full
        .selectors
        .iter_mut()
        .find(|selector| *selector == "bf16/transformer/config.json")?;
    *selector = "bf16/transformer/*".to_owned();
    let key =
        trusted_pinned_ledger_key(&full.base_url, &full.repo, &full.revision, &full.selectors);
    let mut files = read_trusted_pinned_ledger(&trusted_pinned_ledger_path(data_dir, &key), &full)?;
    let selectors = request
        .selectors
        .iter()
        .map(|selector| glob::Pattern::new(selector))
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    files.retain(|file| {
        selectors
            .iter()
            .any(|selector| selector.matches(&file.relative_path.to_string_lossy()))
    });
    selectors
        .iter()
        .all(|selector| {
            files
                .iter()
                .any(|file| selector.matches(&file.relative_path.to_string_lossy()))
        })
        .then_some(files)
}

fn write_trusted_pinned_ledger(path: &Path, ledger: &TrustedPinnedLedger) -> std::io::Result<()> {
    std::fs::create_dir_all(path.parent().expect("ledger path has a parent"))?;
    let body = serde_json::to_vec_pretty(ledger).map_err(std::io::Error::other)?;
    sceneworks_core::fsutil::write_atomic(path, &body)
}
static PINNED_METADATA_CACHE: OnceLock<Mutex<BTreeMap<String, Vec<PortableArtifactFile>>>> =
    OnceLock::new();

/// File-content verification can read several GiB. Keep it off Tokio's request-polling threads.
/// Each installed file is read at most once per host while its filesystem stamp (size, mtime and,
/// on Unix, device, inode and ctime) is unchanged: the verdict lives in the host's
/// [`VerifiedSourceCache`], which the worker shares, and any stamp change re-hashes the file.
/// The blocking task reports its hash progress to the verification that started it
/// ([`crate::model_verification`]).
async fn blocking_source_capture<T: Send + 'static>(
    capture: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    let progress = crate::model_verification::progress_sink();
    tokio::task::spawn_blocking(move || {
        let _installed = progress.as_ref().map(|progress| progress.install());
        capture()
    })
    .await
    .map_err(|error| {
        ApiError::internal(format!("Model source verification task failed: {error}"))
    })?
}

/// This host's hash-once verdict store, the same one the worker opens.
fn verified_source_cache(state: &AppState) -> VerifiedSourceCache {
    VerifiedSourceCache::for_data_dir(&state.settings.data_dir)
}

/// Admission never cancels a hash midway.
fn no_cancellation() -> std::io::Result<()> {
    Ok(())
}

/// The entry slots are part of the private worker payload, not the public catalog. Preserve the
/// exact slot, including an array index, so duplicate model ids cannot swap components on retry.
fn payload_model_entries(payload: &JsonObject) -> Result<Vec<(String, &Value)>, ApiError> {
    let mut entries = Vec::new();
    for key in ["modelManifestEntry", "baseModelManifestEntry"] {
        if let Some(entry) = payload.get(key).filter(|entry| !entry.is_null()) {
            if !entry.is_object() {
                return Err(ApiError::bad_request(format!("{key} must be an object")));
            }
            entries.push((key.to_owned(), entry));
        }
    }
    if let Some(many) = payload.get("modelManifestEntries") {
        let many = many
            .as_array()
            .ok_or_else(|| ApiError::bad_request("modelManifestEntries must be an array"))?;
        for (index, entry) in many.iter().enumerate() {
            if !entry.is_object() {
                return Err(ApiError::bad_request(format!(
                    "modelManifestEntries/{index} must be an object"
                )));
            }
            entries.push((format!("modelManifestEntries/{index}"), entry));
        }
    }
    Ok(entries)
}

/// A pre-registry job may be rebound only from its persisted, server-stamped source carrier.
/// Local paths are locators, not identity: a moved root is allowed, while a changed publisher,
/// import plan, producer, component declaration or model id is not. A path-only user entry has
/// no immutable byte authority and remains unbound.
pub(crate) async fn validate_historical_source_carrier(
    state: &AppState,
    original: &JsonObject,
    current: &JsonObject,
) -> Result<(), ApiError> {
    let old = payload_model_entries(original)?;
    let new = payload_model_entries(current)?;
    if old.is_empty() || old.len() != new.len() {
        return Err(ApiError::bad_request(
            "This historical job has no portable source binding. Upgrade its manifest before retrying.",
        ));
    }
    for ((old_slot, old_entry), (new_slot, new_entry)) in old.iter().zip(new.iter()) {
        let mut old_identity = historical_source_identity(old_entry);
        let new_identity = historical_source_identity(new_entry);
        let source_changed = || {
            incomplete(format!(
                "historical model source {old_slot} differs from its original declaration"
            ))
        };
        if old_slot != new_slot {
            return Err(source_changed());
        }
        let old_entry = old_entry
            .as_object()
            .ok_or_else(|| incomplete("historical model source is not an object"))?;
        let new_entry = new_entry
            .as_object()
            .ok_or_else(|| incomplete("current model source is not an object"))?;
        let plan = old_entry.get("importPlan").and_then(Value::as_object);
        let pinned_plan = plan.is_some_and(|plan| {
            ["checkpointId", "planId", "semanticDigest"]
                .into_iter()
                .all(|key| {
                    plan.get(key)
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.is_empty())
                })
        });
        let precision_refresh = pinned_plan
            && old_entry.get("importQuantFormat") != new_entry.get("importQuantFormat")
            && crate::models::needs_legacy_import_inspection(old_entry)
            && sceneworks_core::source_precision::SourcePrecision::for_entry(new_entry).is_some();
        if precision_refresh {
            // Permit a single provisional identity correction. The original plan and full source
            // ledger below must verify this exact classification before the job can rebind.
            old_identity["importQuantFormat"] = new_identity["importQuantFormat"].clone();
        }
        if old_identity != new_identity {
            return Err(source_changed());
        }
        let produced = old_entry
            .get("provenance")
            .and_then(|value| value.get("trainingJobId"))
            .and_then(Value::as_str)
            .is_some_and(|id| !id.is_empty());
        let pinned = |download: &Value| {
            download
                .get("repo")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
                && download
                    .get("revision")
                    .and_then(Value::as_str)
                    .is_some_and(|s| {
                        s.len() == 40 && s.bytes().all(|byte| byte.is_ascii_hexdigit())
                    })
        };
        // A registered builtin's `paths` are the install locations of its own pinned downloads
        // (`${HF_CACHE}/<repo>`), not a second local authority: its bytes are bound by those
        // pinned revisions. Only a user/imported row's paths name bytes with no publisher.
        let registered_builtin = |entry: &JsonObject| {
            entry.get("catalogScope").and_then(Value::as_str) == Some("builtin")
                && entry
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| sceneworks_core::registry::builtin_model_spec(id).is_some())
        };
        let install_locators_are_pinned =
            registered_builtin(old_entry) && registered_builtin(new_entry);
        let pinned_download = (old_entry.get("download").is_some_and(pinned)
            || old_entry
                .get("downloads")
                .and_then(Value::as_array)
                .is_some_and(|downloads| !downloads.is_empty() && downloads.iter().all(pinned)))
            && !["modelPath", "installedPath"]
                .into_iter()
                .any(|key| old_entry.get(key).is_some_and(|value| !value.is_null()))
            && (install_locators_are_pinned || old_entry.get("paths").is_none_or(Value::is_null))
            && old_entry
                .get("components")
                .and_then(Value::as_array)
                .is_none_or(|components| {
                    components
                        .iter()
                        .all(|component| component.get("path").is_none_or(Value::is_null))
                });
        if !pinned_plan && !produced && !pinned_download {
            return Err(incomplete(format!(
                "historical model source {old_slot} has no immutable byte authority"
            )));
        }
        if pinned_plan {
            let plan = plan.expect("pinned plan has its source declaration");
            let checkpoint_id = plan["checkpointId"].as_str().unwrap().to_owned();
            let plan_id = plan["planId"].as_str().unwrap().to_owned();
            let semantic_digest = plan["semanticDigest"].as_str().unwrap().to_owned();
            let data_dir = state.settings.data_dir.clone();
            let precision_entry = precision_refresh.then(|| new_entry.clone());
            blocking_source_capture(move || {
                let resolved =
                    sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&data_dir)
                        .resolve(&checkpoint_id)
                        .map_err(|error| {
                            incomplete(format!("historical import bytes are invalid: {error}"))
                        })?;
                if resolved.plan.plan_id != plan_id
                    || resolved.record.plan.semantic_digest != semantic_digest
                {
                    return Err(incomplete(
                        "historical import plan differs from its source declaration",
                    ));
                }
                if let Some(entry) = precision_entry {
                    verify_historical_import_precision(&entry, &resolved)?;
                }
                Ok(())
            })
            .await?;
            let provenance =
                sceneworks_core::model_artifacts::provenance::resolved_model_provenance(
                    &state.settings.data_dir,
                    new_entry,
                )
                .map_err(|error| {
                    incomplete(format!("historical import plan is invalid: {error}"))
                })?;
            if provenance.is_none() {
                return Err(incomplete(
                    "historical import plan has no validated provenance",
                ));
            }
            crate::ensure_expected_imported_model_reference(
                state,
                original,
                &Value::Object(new_entry.clone()),
            )?;
        }
        if produced && !pinned_plan {
            // A produced (trained or converted) source has no publisher to re-fetch from: its
            // authority is the producer receipt over the exact local bytes. Verify those bytes
            // now, so a substituted or missing output fails the job instead of waiting forever
            // for a route that can never be proven.
            let source = ["modelPath", "installedPath"]
                .into_iter()
                .find_map(|key| new_entry.get(key).and_then(Value::as_str))
                .or_else(|| {
                    new_entry
                        .get("paths")
                        .and_then(|paths| paths.get("model"))
                        .and_then(Value::as_str)
                })
                .ok_or_else(|| {
                    incomplete(format!(
                        "historical model source {old_slot} has no local producer output"
                    ))
                })?;
            verify_produced_local_source_offloaded(
                state,
                &Value::Object(new_entry.clone()),
                Path::new(source),
            )
            .await
            .map_err(|error| {
                incomplete(format!(
                    "historical model source {old_slot} bytes are missing or changed: {}",
                    error.detail
                ))
            })?;
        }
    }
    Ok(())
}

fn verify_historical_import_precision(
    entry: &JsonObject,
    plan: &sceneworks_core::checkpoint_plan_store::ResolvedCheckpointV1,
) -> Result<(), ApiError> {
    use sceneworks_core::base_weights::{detect_base_weight_file, BaseWeightDetection};

    let refusal = || incomplete("historical import precision differs from the verified plan bytes");
    let (path, component) =
        crate::models::legacy_import_plan_primary_weight_file(entry, plan).ok_or_else(refusal)?;
    if !matches!(
        detect_base_weight_file(path),
        Ok(BaseWeightDetection::Recognized(verdict))
            if verdict.family.as_deref() == Some(plan.family())
                && entry.get("family").and_then(Value::as_str) == Some(plan.family())
                && verdict.component == component
                && entry.get("importQuantFormat").and_then(Value::as_str) == Some(verdict.quant.as_str())
    ) {
        return Err(refusal());
    }
    Ok(())
}

/// The source identity of one model carrier: what names the bytes and the producer, never how
/// the catalog presents them. Display text, UI copy, defaults, limits, capabilities, tags,
/// visibility, license display text and memory evidence may change between releases (or through
/// a presentation-only user override) without changing which bytes a job loads, so they are not
/// compared. Local paths are locators: only their presence is identity, never their value.
pub(crate) fn historical_source_identity(entry: &Value) -> Value {
    const SCALARS: [&str; 10] = [
        "id",
        "type",
        "family",
        "adapter",
        "baseModel",
        "catalogScope",
        "importSourceShape",
        "importQuantFormat",
        "minimaxH3Partition",
        "quantization",
    ];
    // `path` here is a file inside the pinned repository (a swapped weight file is a different
    // source), not a host locator.
    const DOWNLOAD: [&str; 13] = [
        "provider",
        "repo",
        "revision",
        "files",
        "path",
        "variant",
        "subdir",
        "subfolder",
        "componentId",
        "expectedSha256",
        "expectedSizeBytes",
        "weightsSha256",
        "localDerivation",
    ];
    fn pick(value: &Value, keys: &[&str]) -> Value {
        let Some(object) = value.as_object() else {
            return value.clone();
        };
        Value::Object(
            keys.iter()
                .filter_map(|key| Some(((*key).to_owned(), object.get(*key)?.clone())))
                .collect(),
        )
    }
    fn locator() -> Value {
        Value::String("<locator>".to_owned())
    }
    let Some(entry) = entry.as_object() else {
        return Value::Null;
    };
    let mut identity = JsonObject::new();
    for key in SCALARS {
        if let Some(value) = entry.get(key) {
            identity.insert(key.to_owned(), value.clone());
        }
    }
    if let Some(download) = entry.get("download") {
        identity.insert("download".to_owned(), pick(download, &DOWNLOAD));
    }
    for key in ["downloads", "conditionalComponents"] {
        if let Some(downloads) = entry.get(key) {
            let projected = match downloads.as_array() {
                Some(rows) => Value::Array(rows.iter().map(|row| pick(row, &DOWNLOAD)).collect()),
                None => downloads.clone(),
            };
            identity.insert(key.to_owned(), projected);
        }
    }
    if let Some(files) = entry.get("files") {
        identity.insert("files".to_owned(), files.clone());
    }
    if let Some(components) = entry.get("components") {
        let projected = match components.as_array() {
            Some(rows) => Value::Array(
                rows.iter()
                    .map(|row| match row.as_object() {
                        Some(component) => Value::Object(
                            component
                                .iter()
                                .filter(|(key, _)| {
                                    !matches!(
                                        key.as_str(),
                                        "name" | "label" | "description" | "displayName"
                                    )
                                })
                                .map(|(key, value)| {
                                    let value = if key == "path" {
                                        locator()
                                    } else {
                                        value.clone()
                                    };
                                    (key.clone(), value)
                                })
                                .collect(),
                        ),
                        None => row.clone(),
                    })
                    .collect(),
            ),
            None => components.clone(),
        };
        identity.insert("components".to_owned(), projected);
    }
    if let Some(source) = entry.get("source") {
        let mut projected = pick(source, &["provider", "repo", "revision", "variant"]);
        if source.get("path").is_some() {
            projected["path"] = locator();
        }
        identity.insert("source".to_owned(), projected);
    }
    if let Some(plan) = entry.get("importPlan") {
        identity.insert(
            "importPlan".to_owned(),
            pick(plan, &["checkpointId", "planId", "semanticDigest"]),
        );
    }
    if let Some(producer) = entry
        .get("provenance")
        .and_then(|provenance| provenance.get("trainingJobId"))
    {
        identity.insert(
            "provenance".to_owned(),
            serde_json::json!({"trainingJobId": producer}),
        );
    }
    if let Some(trained) = entry.get("trainedCheckpoint") {
        identity.insert(
            "trainedCheckpoint".to_owned(),
            pick(
                trained,
                &[
                    "modelId",
                    "engineModel",
                    "family",
                    "task",
                    "baseModel",
                    "layout",
                ],
            ),
        );
    }
    if let Some(encoder) = entry.get("resolvedTextEncoder") {
        // The authored encoder choice and its source kind are identity; the resolved path is a
        // locator re-derived from this host's catalog, and its bytes are captured separately.
        identity.insert(
            "resolvedTextEncoder".to_owned(),
            pick(encoder, &["selectionId", "sourceKind"]),
        );
    }
    if let Some(paths) = entry.get("paths") {
        let projected = match paths {
            Value::Object(paths) => Value::Object(
                paths
                    .iter()
                    .filter(|(_, value)| !value.is_null())
                    .map(|(key, _)| (key.clone(), locator()))
                    .collect(),
            ),
            _ => Value::Null,
        };
        identity.insert("paths".to_owned(), projected);
    }
    for key in ["modelPath", "installedPath"] {
        if entry.get(key).is_some_and(|value| !value.is_null()) {
            identity.insert(key.to_owned(), locator());
        }
    }
    Value::Object(identity)
}

/// Bind source-affecting authored choices. Prompt, seed and render controls remain in the
/// canonical job payload and may change on an explicitly duplicated job without changing the
/// frozen source. Model/variant/decoder/adapter choices cannot silently change that source.
pub(crate) fn portable_authored_options(payload: &JsonObject) -> Value {
    fn project(value: &Value, parent: Option<&str>) -> Value {
        match value {
            Value::Object(fields) => {
                let mut selected = JsonObject::new();
                for (key, value) in fields {
                    if is_private_or_derived_field(key) {
                        continue;
                    }
                    if key == "poses" {
                        selected.insert(
                            "posesSelected".to_owned(),
                            Value::Bool(value.as_array().is_some_and(|poses| !poses.is_empty())),
                        );
                    } else if key == "referenceAssetId" {
                        selected.insert(
                            "referenceSelected".to_owned(),
                            Value::Bool(value.as_str().is_some_and(|id| !id.trim().is_empty())),
                        );
                    } else if is_source_choice_container(key) {
                        selected.insert(key.clone(), project(value, Some(key)));
                    } else if is_source_choice_leaf(key, parent) {
                        selected.insert(key.clone(), value.clone());
                    }
                }
                Value::Object(selected)
            }
            Value::Array(values) => {
                Value::Array(values.iter().map(|value| project(value, parent)).collect())
            }
            _ => value.clone(),
        }
    }
    let mut options = project(&Value::Object(payload.clone()), None);
    if payload
        .get("modelManifestEntry")
        .and_then(Value::as_object)
        .and_then(sceneworks_core::source_precision::SourcePrecision::for_entry)
        .is_some()
    {
        sceneworks_core::source_precision::clear_precision_selectors(
            options
                .as_object_mut()
                .expect("projection returns an object"),
        );
    }
    if let Some(target) = payload.get("plan").and_then(|plan| plan.get("target")) {
        let selected = options
            .as_object_mut()
            .expect("projection returns an object");
        for (source_key, authored_key) in [
            ("targetId", "trainingTargetId"),
            ("kernel", "trainingKernel"),
            ("baseModel", "trainingBaseModel"),
        ] {
            if let Some(value) = target.get(source_key).and_then(Value::as_str) {
                selected.insert(authored_key.to_owned(), Value::String(value.to_owned()));
            }
        }
        let repa_selected = payload
            .get("plan")
            .and_then(Value::as_object)
            .map(TrainingRouteFacts::from_plan_syntax)
            .and_then(|facts| match facts.repa_weight {
                RouteField::Valid(weight) => Some(weight > 0.0),
                _ => None,
            });
        if let Some(repa_selected) = repa_selected {
            selected.insert("irisRepaSelected".to_owned(), Value::Bool(repa_selected));
        }
    }
    options
}

fn is_source_choice_container(key: &str) -> bool {
    matches!(
        key,
        "advanced"
            | "workflow"
            | "rasterStage"
            | "vectorStage"
            | "phases"
            | "phase"
            | "loras"
            | "lokrs"
            | "controls"
            | "controlWeights"
            | "pidCheckpoint"
            | "veda"
            | "source"
            | "upscale"
            // The YuE2 block's `decoder` names the VAE snapshot the worker's
            // `selected_portable_model_artifact_closure` selects (the generic `decoder` leaf only
            // projects under keys that are already containers), so a duplicate that changes it
            // must not keep the frozen decoder binding (SW-7030).
            | "yue2"
    )
}

fn is_source_choice_leaf(key: &str, parent: Option<&str>) -> bool {
    matches!(
        key,
        "model"
            | "modelId"
            | "baseModel"
            | "irisModel"
            | "checkpointModelId"
            | "sourceRepo"
            | "converter"
            | "baseRepo"
            | "baseSubdir"
            | "sourceFile"
            | "upscalerFile"
            | "modelNameOrPath"
            | "embedder"
            | "engine"
            | "mode"
            | "editMode"
            | "variant"
            | "quantTier"
            | "quant"
            | "mlxQuantize"
            | "convRot"
            | "decoder"
            | "controlMode"
            | "controlImage"
            | "overlayId"
            | "componentId"
            | "textEncoderModel"
            | "enhancerModel"
            | "useUncensoredEnhancer"
            | "enhancePrompt"
            | "tileControlNetRepo"
            | "pidGemma"
            | "usePid"
            | "structuredAnalysisEnabled"
            | "visionAnalysisEnabled"
            | "semanticEmbeddingsEnabled"
            | "enabled"
            | "repo"
            | "revision"
            | "filename"
    ) || matches!(key, "id" | "index") && matches!(parent, Some("loras" | "lokrs" | "controls"))
}

fn is_private_or_derived_field(key: &str) -> bool {
    if key == "baseSubdir" {
        // A tier directory name is authored source choice, unlike physical local locator paths.
        return false;
    }
    if matches!(
        key,
        "modelManifestEntry"
            | "baseModelManifestEntry"
            | "modelManifestEntries"
            | "modelProvenance"
            | "modelArtifactOperation"
            | "expectedImportedModelRef"
            | "repairExpectedBinding"
            | "importPlan"
            | "installedPath"
            | "sourcePath"
            | "sourceUrl"
            | "targetDir"
            | "paths"
            | "path"
            | "modelPath"
            | "outputDir"
            | "credentialHost"
            | "parentJobId"
            | "childJobId"
            | "intermediateAssetId"
            | "jobId"
            | "createdAt"
    ) {
        return true;
    }
    let lower = key.to_ascii_lowercase();
    lower.ends_with("path")
        || lower.ends_with("dir")
        || lower.contains("token")
        || lower.contains("credential")
        || lower.contains("password")
        || lower.contains("secret")
}

/// Called only after the route has canonicalized its payload and source policy. A later worker
/// claim selects one frozen backend/platform route; a retry compares this envelope with the
/// persisted one before any queue mutation.
///
/// Hashing a large model's files for the first time takes as long as it takes: job-creating
/// requests run this through [`crate::model_verification`], which finishes a long verification
/// in the background instead of bounding it with a request timeout (SW-7527).
pub(crate) async fn capture_portable_model_binding(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
) -> Result<Option<PortableJobBinding>, ApiError> {
    crate::models::ensure_payload_run_licenses_acknowledged(state, job_type, payload).await?;
    let requests = SourceProofRequests::default();
    let first = capture_portable_model_binding_inner(
        state,
        job_type,
        payload,
        requested_gpu,
        None,
        Some(&requests),
    )
    .await;
    finish_with_on_demand_source_proof(state, &requests, first, || {
        capture_portable_model_binding_inner(state, job_type, payload, requested_gpu, None, None)
    })
    .await
}

/// Verify on use. When `first` was refused only because no live worker advertises a source the
/// request needs, ask the eligible workers to prove what `requests` recorded, then `retry` until
/// their claims bind, the refusal is no longer about missing sources, or every asked worker has
/// answered and delivered the heartbeats that carry what it proved. Admission and frozen replay
/// share this, so a retry or duplicate recovers exactly as a fresh submission does.
async fn finish_with_on_demand_source_proof<T, F, Fut>(
    state: &AppState,
    requests: &SourceProofRequests,
    first: Result<T, ApiError>,
    mut retry: F,
) -> Result<T, ApiError>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, ApiError>>,
{
    match &first {
        Err(error) if is_incomplete_source_refusal(error) && !requests.is_empty() => {}
        _ => return first,
    }
    let deadline = Instant::now() + SOURCE_CHALLENGE_TIMEOUT;
    let _capacity = tokio::time::timeout_at(
        deadline.into(),
        state.portable_source_probe_slots.clone().acquire_owned(),
    )
    .await
    .map_err(|_| source_capture_timeout())?
    .map_err(|_| incomplete("local source proof capacity is closed"))?;
    let (challenges, workers) = issue_source_proof_challenges(state, requests);
    let mut answered_at: Option<Instant> = None;
    // Each asked worker's heartbeat count when the last answer arrived.
    let mut heartbeats_at_answer = None;
    let mut settled = false;
    let outcome = loop {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let Ok(attempt) = tokio::time::timeout_at(deadline.into(), retry()).await else {
            break Err(source_capture_timeout());
        };
        if !matches!(&attempt, Err(error) if is_incomplete_source_refusal(error)) {
            break attempt;
        }
        // `settled` was set last round: this attempt already saw every post-answer claim.
        if settled
            || Instant::now() >= deadline
            || answered_at.is_some_and(|at| at.elapsed() >= SOURCE_PROOF_ANSWER_GRACE)
        {
            break attempt;
        }
        if answered_at.is_none() && source_proof_challenges_answered(state, &challenges) {
            answered_at = Some(Instant::now());
            heartbeats_at_answer = Some(worker_heartbeat_counts(state, &workers).await);
        }
        if let Some(baseline) = &heartbeats_at_answer {
            settled = workers_published_since(state, baseline).await;
        }
    };
    retire_source_proof_challenges(state, &challenges);
    outcome
}

/// Replay keeps the admitted immutable source even when a mutable repository head moves.
/// The caller supplies the original canonical source carriers in `payload`; this checks their
/// present bytes, current server route policy, and every frozen route member before enqueue.
pub(crate) async fn validate_frozen_replay_binding(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
    frozen: &PortableJobBinding,
) -> Result<PortableJobBinding, ApiError> {
    crate::models::ensure_payload_run_licenses_acknowledged(state, job_type, payload).await?;
    let requests = SourceProofRequests::default();
    let first = validate_frozen_replay_binding_inner(
        state,
        job_type,
        payload,
        requested_gpu,
        frozen,
        Some(&requests),
    )
    .await;
    finish_with_on_demand_source_proof(state, &requests, first, || {
        validate_frozen_replay_binding_inner(state, job_type, payload, requested_gpu, frozen, None)
    })
    .await
}

/// A current catalog row can supply new precision facts to a frozen replay only if its primary
/// byte ledger is the one that was admitted. The regular replay check still owns route policy
/// and availability of every member of the original closure.
pub(crate) async fn verify_replay_precision_source(
    state: &AppState,
    entry: &Value,
    frozen: &PortableJobBinding,
) -> Result<(), ApiError> {
    const SLOT: &str = "modelManifestEntry";
    frozen
        .validate()
        .map_err(|error| incomplete(error.to_string()))?;
    let members = capture_local_model_entry_offloaded(state, entry, SLOT).await?;
    let primary = members
        .iter()
        .find(|member| member.role == ArtifactMemberRole::Primary)
        .ok_or_else(|| incomplete("replay precision has no verified primary source"))?;
    if !frozen.routes.values().all(|route| {
        route.models.iter().any(|model| {
            model.slot == SLOT
                && entry.get("id").and_then(Value::as_str) == Some(model.model_id.as_str())
                && model.members.iter().any(|member| {
                    member.role == ArtifactMemberRole::Primary
                        && member.source == primary.source
                        && member.files == primary.files
                })
        })
    }) {
        return Err(incomplete(
            "The current source precision belongs to different bytes than the frozen replay source.",
        ));
    }
    Ok(())
}

async fn validate_frozen_replay_binding_inner(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
    frozen: &PortableJobBinding,
    proof_requests: Option<&SourceProofRequests>,
) -> Result<PortableJobBinding, ApiError> {
    frozen
        .validate()
        .map_err(|error| incomplete(error.to_string()))?;
    // The private persisted ledger was authenticated at original admission. Replay checks the
    // current source policy and exact local/worker availability without contacting mutable HEAD
    // or requiring a second publisher metadata lookup during an API network outage.
    let candidate = replay_from_frozen_policy(
        &state.settings.data_dir,
        job_type,
        payload,
        requested_gpu,
        frozen,
    )?;
    for (key, route) in &candidate.routes {
        if frozen.routes.get(key) != Some(route) {
            return Err(incomplete(format!(
                "replay source route {key} differs from its frozen identity"
            )));
        }
    }
    filter_replay_routes_by_registered_claims(
        state,
        job_type,
        payload,
        requested_gpu,
        candidate,
        proof_requests,
    )
    .await
}

fn replay_from_frozen_policy(
    data_dir: &Path,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
    frozen: &PortableJobBinding,
) -> Result<PortableJobBinding, ApiError> {
    let authored = portable_authored_options(payload);
    if authored != frozen.authored_options {
        return Err(incomplete(
            "replay source-affecting choices differ from frozen admission",
        ));
    }
    let (authored_options, route_options) = route_option_facts(job_type, payload)?;
    if matches!(&authored_options.model_path, RouteField::Valid(path) if !path.trim().is_empty()) {
        return Err(incomplete(
            "unregistered modelPath cannot be replayed from a remote worker root",
        ));
    }
    let entries = payload_model_entries(payload)?;
    let mut routes = BTreeMap::new();
    for (backend, platform) in crate::portable_routes::eligible_portable_routes_resolved(
        job_type,
        payload,
        &entries,
        requested_gpu,
        data_dir,
        &route_options,
    )? {
        let key = format!("{backend}:{platform}");
        let Some(route) = frozen.routes.get(&key) else {
            // Initial admission may have frozen only routes with a worker able to prove the
            // complete local Digest closure. A newly eligible route cannot expand replay,
            // and an explicit GPU id selects a backend, not a platform: intersect the
            // enumerated platforms with the frozen routes for that backend and reject
            // only when no compatible route remains (the empty check below).
            continue;
        };
        if route.models.len() != entries.len() {
            return Err(incomplete("replay model carrier count changed"));
        }
        for (slot, entry) in &entries {
            let model = route
                .models
                .iter()
                .find(|model| model.slot == *slot)
                .ok_or_else(|| incomplete(format!("replay model slot {slot} was not frozen")))?;
            if entry.get("id").and_then(Value::as_str) != Some(&model.model_id) {
                return Err(incomplete(format!(
                    "replay model slot {slot} changed identity"
                )));
            }
        }
        let selected = crate::portable_routes::selected_route_source_rows_resolved(
            job_type,
            payload,
            &entries,
            &backend,
            &platform,
            &route_options,
        )
        .map_err(incomplete)?;
        for source in selected {
            let model = route
                .models
                .iter()
                .find(|model| model.slot == source.model_slot)
                .ok_or_else(|| incomplete("replay selected source lost its model slot"))?;
            if frozen_source_member(Some(model), &source.role, &source.component_id)?.is_none() {
                return Err(incomplete("replay selected source was not frozen"));
            }
        }
        routes.insert(key, route.clone());
    }
    if routes.is_empty() {
        return Err(incomplete(
            "replay has no currently authorized source route",
        ));
    }
    PortableJobBinding::new(authored, routes).map_err(|error| incomplete(error.to_string()))
}

async fn filter_replay_routes_by_registered_claims(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
    candidate: PortableJobBinding,
    proof_requests: Option<&SourceProofRequests>,
) -> Result<PortableJobBinding, ApiError> {
    let mut available = BTreeMap::new();
    for (key, route) in &candidate.routes {
        let requires_worker_claim = route
            .models
            .iter()
            .flat_map(|model| &model.members)
            .any(|member| !matches!(member.source, PortableSourceIdentity::Revision { .. }));
        if !requires_worker_claim {
            available.insert(key.clone(), route.clone());
            continue;
        }
        let sets = state
            .jobs_store
            .portable_source_claim_sets_for_job_route(
                &route.backend,
                &route.platform,
                requested_gpu,
                state.settings.worker_timeout_seconds,
                job_type,
                payload,
            )
            .map_err(|error| {
                incomplete(format!(
                    "worker source availability is unavailable: {error}"
                ))
            })?;
        let matched = if route_has_local_utility_primary(job_type, route) {
            wait_for_utility_source_proof(state, job_type, payload, requested_gpu, route).await?
        } else {
            sets.iter()
                .any(|claims| replay_route_claims_match(route, payload, claims).is_ok())
        };
        if matched {
            available.insert(key.clone(), route.clone());
        } else if !route_has_local_utility_primary(job_type, route) {
            // Verify on use, against the frozen route: its exact Digest files, or a full pass
            // when a frozen worker claim is what no worker advertises right now.
            let needs_worker_claim = route
                .models
                .iter()
                .flat_map(|model| &model.members)
                .any(|member| matches!(member.source, PortableSourceIdentity::WorkerClaim { .. }));
            record_source_proof_request(
                state,
                job_type,
                payload,
                requested_gpu,
                &route.backend,
                &route.platform,
                proof_requests,
                unclaimed_digest_members(route, payload, &sets),
                needs_worker_claim,
            )
            .await?;
        }
    }
    if available.is_empty() {
        return Err(incomplete(
            "frozen local source is unavailable from every eligible worker",
        ));
    }
    PortableJobBinding::new(candidate.authored_options, available)
        .map_err(|error| incomplete(error.to_string()))
}

fn replay_route_claims_match(
    route: &PortableRouteBinding,
    payload: &JsonObject,
    claims: &[PortableSourceClaim],
) -> Result<(), ApiError> {
    let value = Value::Object(payload.clone());
    for model in &route.models {
        for member in &model.members {
            match &member.source {
                PortableSourceIdentity::Digest { sha256 } => {
                    let source_id = registered_digest_member_claim_id(model, member, &value)
                        .map_err(|error| incomplete(error.to_string()))?;
                    if !claims.iter().any(|claim| {
                        claim.source_id == source_id
                            && claim.provenance == PortableSourceProvenance::OperatorOverride
                            && claim.files == member.files
                            && portable_closure_sha256(&claim.files).ok().as_deref()
                                == Some(sha256.as_str())
                    }) {
                        return Err(incomplete(format!(
                            "registered worker source {source_id} differs from frozen bytes"
                        )));
                    }
                }
                PortableSourceIdentity::WorkerClaim { .. } => {
                    if !claims
                        .iter()
                        .any(|claim| claim.matches_worker_claim_member(member).is_ok())
                    {
                        return Err(incomplete("frozen worker source claim is unavailable"));
                    }
                }
                PortableSourceIdentity::Revision { .. } => {}
            }
        }
    }
    Ok(())
}

/// A vector workflow may fail before it creates its raster child. Its parent nevertheless froze
/// the raster carrier under `modelManifestEntries/0`; derive the child identity from those exact
/// bytes after checking the recorded raster model and current child route policy.
pub(crate) async fn derive_vector_raster_child_binding(
    state: &AppState,
    child_type: &JobType,
    child_payload: &JsonObject,
    requested_gpu: &str,
    parent_frozen: &PortableJobBinding,
) -> Result<PortableJobBinding, ApiError> {
    if *child_type != JobType::ImageGenerate {
        return Err(incomplete("vector raster child has an unexpected job type"));
    }
    parent_frozen
        .validate()
        .map_err(|error| incomplete(error.to_string()))?;
    let recorded_model = parent_frozen
        .authored_options
        .pointer("/workflow/rasterStage/model")
        .and_then(Value::as_str)
        .ok_or_else(|| incomplete("vector parent has no recorded raster model"))?;
    if child_payload.get("model").and_then(Value::as_str) != Some(recorded_model) {
        return Err(incomplete("vector raster child changed the recorded model"));
    }
    let entries = payload_model_entries(child_payload)?;
    if entries.len() != 1
        || entries[0].0 != "modelManifestEntry"
        || entries[0].1.get("id").and_then(Value::as_str) != Some(recorded_model)
    {
        return Err(incomplete(
            "vector raster child has no original model carrier",
        ));
    }
    let authored = portable_authored_options(child_payload);
    let authored_hash = canonical_authored_options_sha256(&authored)
        .map_err(|error| incomplete(error.to_string()))?;
    let (_, route_options) = route_option_facts(child_type, child_payload)?;
    let mut routes = BTreeMap::new();
    for (backend, platform) in crate::portable_routes::eligible_portable_routes_resolved(
        child_type,
        child_payload,
        &entries,
        requested_gpu,
        &state.settings.data_dir,
        &route_options,
    )? {
        let key = format!("{backend}:{platform}");
        let Some(parent_route) =
            frozen_vector_child_route(&parent_frozen.routes, &key, requested_gpu)?
        else {
            continue;
        };
        let raster = parent_route
            .models
            .iter()
            .find(|model| model.slot == "modelManifestEntries/0")
            .ok_or_else(|| incomplete("vector parent did not freeze the raster source"))?;
        if raster.model_id != recorded_model {
            return Err(incomplete("vector parent raster identity changed"));
        }
        let members = raster
            .members
            .iter()
            .cloned()
            .map(|mut member| {
                if let Some(id) = member.component_id.as_mut() {
                    if let Some(suffix) = id.strip_prefix("modelManifestEntries/0/") {
                        *id = format!("modelManifestEntry/{suffix}");
                    }
                }
                member
            })
            .collect();
        let mut model = PortableModelBinding::new(
            "modelManifestEntry",
            &raster.model_id,
            &backend,
            &raster.variant,
            raster.tier.clone(),
            &authored_hash,
            members,
        )
        .map_err(|error| incomplete(error.to_string()))?;
        if let Some(plan) = &raster.checkpoint_plan {
            model = model
                .with_checkpoint_plan(plan.clone())
                .map_err(|error| incomplete(error.to_string()))?;
        }
        let mut route = PortableRouteBinding::new(&backend, &platform, vec![model])
            .map_err(|error| incomplete(error.to_string()))?;
        if let Some(expected) = expected_image_provider(
            child_type,
            child_payload,
            &route_options,
            &entries,
            &backend,
            &[],
        ) {
            route = route
                .with_expected_provider(expected)
                .map_err(|error| incomplete(error.to_string()))?;
        }
        routes.insert(key, route);
    }
    if routes.is_empty() {
        return Err(incomplete(
            "vector parent has no compatible frozen child route",
        ));
    }
    let frozen_child =
        PortableJobBinding::new(authored, routes).map_err(|error| incomplete(error.to_string()))?;
    validate_frozen_replay_binding(
        state,
        child_type,
        child_payload,
        requested_gpu,
        &frozen_child,
    )
    .await
}

fn frozen_vector_child_route<'a>(
    routes: &'a BTreeMap<String, PortableRouteBinding>,
    key: &str,
    requested_gpu: &str,
) -> Result<Option<&'a PortableRouteBinding>, ApiError> {
    match routes.get(key) {
        Some(route) => Ok(Some(route)),
        // A local raster source may have been provable on only a subset of workers. A child
        // cannot add a route the parent did not freeze, but Auto can keep its valid routes.
        None if requested_gpu == "auto" => Ok(None),
        None => Err(incomplete(format!(
            "vector parent did not freeze child route {key}"
        ))),
    }
}

async fn capture_portable_model_binding_inner(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    requested_gpu: &str,
    frozen: Option<&PortableJobBinding>,
    proof_requests: Option<&SourceProofRequests>,
) -> Result<Option<PortableJobBinding>, ApiError> {
    if *job_type == JobType::ImageAiAnalysis {
        let gpu =
            crate::inprocess_worker_gpu_id(std::env::var("SCENEWORKS_RUST_WORKER_GPU_ID").ok());
        let scope = std::env::var("SCENEWORKS_UTILITY_JOBS").ok();
        if !state.settings.run_utility_inprocess
            || !sceneworks_core::worker_scope::api_utility_supports_image_analysis(
                &gpu,
                scope.as_deref(),
            )
        {
            return Err(ApiError::model_artifact_conflict(
                "Open this image in the installed SceneWorks desktop app. Image analysis requires its in-process CPU worker with all utility jobs enabled.",
                "image_analysis_local_worker_unavailable",
            ));
        }
    }
    if *job_type == JobType::ModelConvert {
        for key in ["sourceFile", "upscalerFile"] {
            if let Some(file) = payload.get(key).and_then(Value::as_str) {
                if key == "upscalerFile" && file.is_empty() {
                    continue;
                }
                if file.starts_with('/')
                    || file.contains(['\\', ':', '\0'])
                    || file
                        .split('/')
                        .any(|part| part.is_empty() || matches!(part, "." | ".."))
                {
                    return Err(incomplete(format!(
                        "conversion {key} is not a portable repository-relative file"
                    )));
                }
            }
        }
        if let Some(subdir) = payload.get("baseSubdir").and_then(Value::as_str) {
            if !subdir.is_empty()
                && (matches!(subdir, "." | "..")
                    || !subdir.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')
                    }))
            {
                return Err(incomplete(
                    "conversion baseSubdir is not a portable tier name",
                ));
            }
        }
    }
    if sceneworks_core::model_artifacts::portable_binding::model_free_job(job_type, payload) {
        return Ok(None);
    }
    let entries = payload_model_entries(payload)?;
    if entries.is_empty() {
        return Err(incomplete(
            "model-backed job has no canonical model source carrier",
        ));
    }
    let (authored_option_facts, route_options) = route_option_facts(job_type, payload)?;
    if matches!(job_type, JobType::LoraTrain | JobType::ControlTraining) {
        let base = payload
            .get("plan")
            .and_then(|plan| plan.pointer("/target/baseModel"))
            .and_then(Value::as_str)
            .ok_or_else(|| incomplete("training plan has no base model"))?;
        if !entries
            .iter()
            .any(|(_, entry)| entry.get("id").and_then(Value::as_str) == Some(base))
        {
            return Err(incomplete(
                "training base has no matching canonical model carrier",
            ));
        }
    }
    let authored_options = portable_authored_options(payload);
    if frozen.is_some_and(|frozen| frozen.authored_options != authored_options) {
        return Err(incomplete(
            "replay source-affecting choices differ from frozen admission",
        ));
    }
    let authored_hash = canonical_authored_options_sha256(&authored_options)
        .map_err(|error| incomplete(error.to_string()))?;
    let mut routes = BTreeMap::new();
    // Every authorized route that could not bind, with its own reason. Reporting only the last one
    // made a Windows host whose Candle route failed read as a missing macOS worker, because the MLX
    // route is visited first and a skipped Candle route never replaced its error.
    let mut route_failures: Vec<(String, ApiError)> = Vec::new();
    for (backend, platform) in crate::portable_routes::eligible_portable_routes_resolved(
        job_type,
        payload,
        &entries,
        requested_gpu,
        &state.settings.data_dir,
        &route_options,
    )? {
        let frozen_route = frozen
            .map(|frozen| {
                frozen
                    .routes
                    .get(&format!("{backend}:{platform}"))
                    .ok_or_else(|| incomplete("replay route was not admitted originally"))
            })
            .transpose()?;
        let selected_sources = crate::portable_routes::selected_route_source_rows_resolved(
            job_type,
            payload,
            &entries,
            &backend,
            &platform,
            &route_options,
        )
        .map_err(incomplete)?;
        for source in &selected_sources {
            if !entries.iter().any(|(slot, _)| *slot == source.model_slot) {
                return Err(incomplete(format!(
                    "selected source {} has no model carrier slot {}",
                    source.component_id, source.model_slot
                )));
            }
        }
        let uses_worker_claims = selected_sources.iter().any(|source| {
            matches!(
                &source.source,
                SelectedSourceLocation::OperatorCachedRepo(_)
                    | SelectedSourceLocation::ConversionBorrow { .. }
                    | SelectedSourceLocation::PreferredWorkerClaim { .. }
                    | SelectedSourceLocation::OperatorOverrideOrManifest { .. }
            )
        });
        let worker_only_source = selected_sources.iter().any(|source| {
            matches!(
                &source.source,
                SelectedSourceLocation::OperatorCachedRepo(_)
                    | SelectedSourceLocation::ConversionBorrow { .. }
                    | SelectedSourceLocation::PreferredWorkerClaim { .. }
            )
        });
        let mut claim_sets = if uses_worker_claims {
            state
                .jobs_store
                .portable_source_claim_sets_for_job_route(
                    &backend,
                    &platform,
                    requested_gpu,
                    state.settings.worker_timeout_seconds,
                    job_type,
                    payload,
                )
                .map_err(|error| {
                    incomplete(format!("worker source claims are unavailable: {error}"))
                })?
        } else {
            vec![PortableClaimSet::default()]
        };
        if claim_sets.is_empty() && !worker_only_source {
            // A pinned manifest default remains admissible when no worker advertises an optional
            // operator override. Its exact Revision bytes are verified when a worker claims it.
            claim_sets.push(PortableClaimSet::default());
        }
        let preferred_count = |claims: &[PortableSourceClaim]| {
            selected_sources
                .iter()
                .filter_map(|source| match &source.source {
                    SelectedSourceLocation::PreferredWorkerClaim { preferred_id, .. } => {
                        Some(*preferred_id)
                    }
                    SelectedSourceLocation::OperatorOverrideOrManifest { source_id, .. } => {
                        Some(*source_id)
                    }
                    _ => None,
                })
                .filter(|source_id| claims.iter().any(|claim| claim.source_id == *source_id))
                .count()
        };
        claim_sets.sort_by(|left, right| {
            preferred_count(right)
                .cmp(&preferred_count(left))
                .then_with(|| {
                    conversion_claim_tier_rank(&selected_sources, left)
                        .cmp(&conversion_claim_tier_rank(&selected_sources, right))
                })
        });
        let mut selected_route = None;
        let mut route_error = None;
        // Exact local sources no live claim covers, and whether a worker-claim capture failed.
        let mut unproved_sources = Vec::new();
        let mut capture_failed = false;
        for source_claims in &claim_sets {
            let mut models = Vec::with_capacity(entries.len());
            let mut failed = None;
            for (index, (slot, entry)) in entries.iter().enumerate() {
                let frozen_model = frozen_route
                    .map(|route| {
                        route
                            .models
                            .iter()
                            .find(|model| model.slot == *slot)
                            .ok_or_else(|| {
                                incomplete(format!("replay model slot {slot} was not frozen"))
                            })
                    })
                    .transpose()?;
                match capture_model_slot(
                    state,
                    job_type,
                    payload,
                    slot,
                    entry,
                    &backend,
                    &platform,
                    &authored_hash,
                    &authored_option_facts,
                    &route_options,
                    index == 0,
                    &selected_sources,
                    source_claims,
                    frozen_model,
                )
                .await
                {
                    Ok(model) => models.push(model),
                    Err(error) => {
                        failed = Some(error);
                        break;
                    }
                }
            }
            if let Some(error) = failed {
                capture_failed = true;
                route_error = Some(error);
                continue;
            }
            let mut route = PortableRouteBinding::new(&backend, &platform, models)
                .map_err(|error| incomplete(error.to_string()))?;
            if let Some(expected) = expected_image_provider(
                job_type,
                payload,
                &route_options,
                &entries,
                &backend,
                &selected_sources,
            ) {
                route = route
                    .with_expected_provider(expected)
                    .map_err(|error| incomplete(error.to_string()))?;
            }
            let has_digest = route
                .models
                .iter()
                .flat_map(|model| &model.members)
                .any(|member| matches!(member.source, PortableSourceIdentity::Digest { .. }));
            if has_digest {
                let proof_sets = if uses_worker_claims {
                    vec![source_claims.clone()]
                } else {
                    state
                        .jobs_store
                        .portable_source_claim_sets_for_job_route(
                            &backend,
                            &platform,
                            requested_gpu,
                            state.settings.worker_timeout_seconds,
                            job_type,
                            payload,
                        )
                        .map_err(|error| {
                            incomplete(format!("worker source claims are unavailable: {error}"))
                        })?
                };
                let proved = if route_has_local_utility_primary(job_type, &route) {
                    wait_for_utility_source_proof(state, job_type, payload, requested_gpu, &route)
                        .await?
                } else {
                    proof_sets
                        .iter()
                        .any(|claims| replay_route_claims_match(&route, payload, claims).is_ok())
                };
                if !proved {
                    if !route_has_local_utility_primary(job_type, &route) {
                        for source in unclaimed_digest_members(&route, payload, &proof_sets) {
                            if !unproved_sources.contains(&source) {
                                unproved_sources.push(source);
                            }
                        }
                    }
                    route_error = Some(incomplete(format!(
                        "no eligible worker advertises the complete local source closure for {backend}:{platform}"
                    )));
                    continue;
                }
            }
            selected_route = Some(route);
            break;
        }
        if let Some(route) = selected_route {
            if *job_type == JobType::ImageAiAnalysis
                && !sceneworks_core::image_ai_analysis::is_detector_route(&route)
            {
                return Err(incomplete(
                    sceneworks_core::image_ai_analysis::INSTALL_MESSAGE,
                ));
            }
            routes.insert(route.key(), route);
        } else {
            // Verify on use: an exact local source no live claim covers is challenged by its files;
            // a worker-claim source the capture could not find (its worker has not verified it
            // yet) needs that worker's full verification pass.
            record_source_proof_request(
                state,
                job_type,
                payload,
                requested_gpu,
                &backend,
                &platform,
                proof_requests,
                unproved_sources,
                uses_worker_claims && (capture_failed || claim_sets.is_empty()),
            )
            .await?;
            // A worker-only source with no eligible worker yields no claim set, so the loop above
            // never ran; that is this route's failure, not a reason to keep an earlier route's.
            let error = route_error.unwrap_or_else(|| {
                incomplete(format!(
                    "no eligible worker advertises the complete selected source closure for {backend}:{platform}"
                ))
            });
            route_failures.push((format!("{backend}:{platform}"), error));
        }
    }
    if routes.is_empty() {
        return Err(combined_route_failure(route_failures));
    }
    PortableJobBinding::new(authored_options, routes)
        .map(Some)
        .map_err(|error| incomplete(error.to_string()))
}

fn conversion_claim_tier_rank(
    selected_sources: &[SelectedRouteSource],
    claims: &[PortableSourceClaim],
) -> usize {
    selected_sources
        .iter()
        .filter_map(|source| match &source.source {
            SelectedSourceLocation::ConversionBorrow {
                repo,
                preferred_subdir,
            } => Some((repo.as_str(), preferred_subdir.as_deref())),
            _ => None,
        })
        .map(|(repo, preferred)| {
            let mut tiers = preferred
                .filter(|tier| !tier.is_empty())
                .map(|tier| vec![tier])
                .unwrap_or_else(|| vec!["root"]);
            if preferred.is_some() {
                for fallback in ["bf16", "q8", "q4"] {
                    if !tiers.contains(&fallback) {
                        tiers.push(fallback);
                    }
                }
            }
            claims
                .iter()
                .filter_map(|claim| {
                    let (claim_repo, _, tier) =
                        sceneworks_core::portable_sources::parse_flux2_convert_base_claim_id(
                            &claim.source_id,
                        )?;
                    (claim_repo == repo)
                        .then(|| tiers.iter().position(|candidate| *candidate == tier))
                        .flatten()
                })
                .min()
                .unwrap_or(usize::MAX / 2)
        })
        .sum::<usize>()
}

fn incomplete(message: impl Into<String>) -> ApiError {
    ApiError::model_artifact_conflict(message.into(), "model_artifact_incomplete")
}

/// The server's row for an imported MOSS checkpoint as this request stages it. Enqueue adds the
/// package of the selected step mode to the job's copy, and the prompt enhancer's head whenever it
/// is installed, so the comparison adds the same ones; any other difference is still refused.
fn registered_with_selected_components(
    registered: Value,
    stamped: &Value,
    payload: &JsonObject,
) -> Result<Value, String> {
    use sceneworks_core::moss_image;
    let Some(entry) = registered.as_object() else {
        return Ok(registered);
    };
    let policy = entry.get("policyModel").or_else(|| entry.get("id"));
    if !policy
        .and_then(Value::as_str)
        .is_some_and(moss_image::is_moss)
    {
        return Ok(registered);
    }
    let advanced = payload.get("advanced").and_then(Value::as_object);
    let options = moss_image::options(advanced.unwrap_or(&JsonObject::new()))?;
    let purposes = moss_image::request_purposes(payload, &options);
    let selected = moss_image::selected_components_for_purposes(entry, &purposes)?;
    // Enqueue binds the installed head whether or not this request enhances, and one that enhances
    // needs it. The row compared is always the registered one.
    let bound = moss_image::enhances_prompt(payload)
        || stamped
            .as_object()
            .is_some_and(moss_image::binds_enhancer_head);
    Ok(Value::Object(moss_image::with_installed_enhancer_head(
        selected,
        entry,
        |_| bound,
    )))
}

/// The refusal for an installed model whose snapshot lost files its receipt or pinned source names.
fn missing_installed_files(repo: &str, revision: &str, missing: &[String]) -> ApiError {
    const NAMED: usize = 3;
    let mut names = missing
        .iter()
        .take(NAMED)
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(", ");
    if missing.len() > NAMED {
        names.push_str(&format!(" and {} more", missing.len() - NAMED));
    }
    incomplete(format!(
        "installed {repo}@{revision} is missing files: {names}. Download the model again in Model \
         Manager to repair it"
    ))
}

/// The refusal for a request no authorized route could bind. One failed route, or several that
/// failed for the same reason, keeps its own error exactly. Otherwise several keep the last route's status and code (what clients branch on) but name every
/// route's reason, so the operator sees the route their host actually serves.
fn combined_route_failure(failures: Vec<(String, ApiError)>) -> ApiError {
    let count = failures.len();
    let mut failures = failures.into_iter();
    let Some((first_route, first)) = failures.next() else {
        return incomplete("no authorized worker route has an exact source binding");
    };
    if count == 1
        || failures
            .as_slice()
            .iter()
            .all(|(_, error)| error.detail == first.detail && error.code == first.code)
    {
        return first;
    }
    let mut details = vec![format!("{first_route}: {}", first.detail)];
    let mut last = first;
    for (route, error) in failures {
        details.push(format!("{route}: {}", error.detail));
        last = error;
    }
    last.detail = format!(
        "no authorized worker route could bind this request ({})",
        details.join("; ")
    );
    last
}

struct TrainingBaseSelection {
    path: PathBuf,
    tier: String,
}

/// The native trainer loads plan.target.baseModelPath directly. Its effective tier is determined
/// by the training target, independently of a generation catalog's default tier.
fn training_base_selection(
    job_type: &JobType,
    payload: &JsonObject,
    model_id: &str,
) -> Result<Option<TrainingBaseSelection>, ApiError> {
    if !matches!(job_type, JobType::LoraTrain | JobType::ControlTraining) {
        return Ok(None);
    }
    let target = payload
        .get("plan")
        .and_then(|plan| plan.get("target"))
        .and_then(Value::as_object)
        .ok_or_else(|| incomplete("training plan has no canonical target"))?;
    let base = target
        .get("baseModel")
        .and_then(Value::as_str)
        .ok_or_else(|| incomplete("training plan has no base model"))?;
    if base != model_id {
        return Ok(None);
    }
    let path = target
        .get("baseModelPath")
        .and_then(Value::as_str)
        .filter(|path| !path.trim().is_empty())
        .ok_or_else(|| incomplete("training plan has no resolved base model path"))?;
    // The base tier comes from the one selection the worker's portable guard also reads, so the
    // admitted binding and the worker's verified closure name the same tier (MiniMax-H3-Image:
    // the plan's frozen `advanced.baseTier`, whose directory is `baseModelPath`).
    let tier = admitted_runtime_variant(job_type, payload, "", model_id)
        .map_err(incomplete)?
        .unwrap_or_else(|| "bf16".to_owned());
    Ok(Some(TrainingBaseSelection {
        path: PathBuf::from(path),
        tier,
    }))
}

/// A builtin training path is allowed only inside the selected pinned snapshot (or, for a
/// catalog-pinned `localDerivation` QLoRA tier such as FLUX.3 `q4`/`q8`, its exact verified
/// derived snapshot directory alongside the pinned publisher snapshot). Rehash the exact
/// directory the native trainer will open and compare it to the publisher's immutable file tree.
async fn verify_training_primary_path(
    state: &AppState,
    model_id: &str,
    training: &TrainingBaseSelection,
    download: &Value,
    members: &[PortableArtifactMember],
) -> Result<(), ApiError> {
    let selected_path = &training.path;
    let repo = required_download_string(download, "repo")?;
    let revision = required_download_string(download, "revision")?;
    let library = sceneworks_core::hf_home::model_source_library(&state.settings.data_dir);
    let allowed = vec![library.root().to_path_buf()];
    let resolver = ModelArtifactResolver::new(library);
    let (_, snapshot) = resolver
        .discover_source_snapshot(repo, Some(revision))
        .map_err(|error| {
            incomplete(format!(
                "training base pinned snapshot is unavailable: {error}"
            ))
        })?;
    let snapshot = confine_artifact_path(&snapshot, &allowed)
        .map_err(|error| incomplete(error.to_string()))?;
    if let Some(derivation) =
        sceneworks_core::model_artifacts::artifact_selection::local_derivation(download)
    {
        use sceneworks_core::model_artifacts::artifact_selection::{
            derived_snapshot_state, local_derivation_snapshot_dir, DerivedSnapshotState,
        };
        let expected_dir = local_derivation_snapshot_dir(
            &state.settings.data_dir,
            model_id,
            &training.tier,
            &derivation,
        )
        .ok_or_else(|| incomplete("training base local derivation names no plain path"))?;
        let actual = std::fs::canonicalize(selected_path)
            .map_err(|_| incomplete("training base derived path is unavailable"))?;
        let expected = std::fs::canonicalize(&expected_dir)
            .map_err(|_| incomplete("training base pinned derived snapshot is unavailable"))?;
        if actual != expected {
            return Err(incomplete(
                "training base path does not match its pinned derived snapshot",
            ));
        }
        if derived_snapshot_state(&actual, &derivation) != DerivedSnapshotState::Verified {
            return Err(incomplete(
                "training base derived snapshot does not verify against its catalog pin",
            ));
        }
        return Ok(());
    }
    let selected = confine_artifact_path(selected_path, &allowed)
        .map_err(|error| incomplete(error.to_string()))?;
    let prefix = selected
        .strip_prefix(&snapshot)
        .map_err(|_| incomplete("training base path is outside its pinned publisher snapshot"))?;
    let mut actual = capture_local_source_files_offloaded(state, &selected, &allowed).await?;
    if prefix.as_os_str().is_empty()
        && repo == sceneworks_core::training::ideogram::BASE_REPO
        && revision == sceneworks_core::training::ideogram::BASE_REVISION
        && download.get("variant").and_then(Value::as_str) == Some("bf16")
    {
        actual.retain(|file| !is_ideogram_snapshot_documentation(&file.relative_path));
    }
    let remote = members
        .iter()
        .find(|member| member.role == ArtifactMemberRole::Primary)
        .ok_or_else(|| incomplete("training base has no pinned primary member"))?;
    // A base whose co-requisite components share its pinned snapshot (MiniMax-H3-Image: the DiT,
    // VAE, tokenizer and processor under one revision) is trained from that snapshot root, so the
    // selected directory holds those members' pinned files too. Count every member of the same
    // repository revision; any other byte under the path still refuses the base.
    let same_snapshot = |member: &&PortableArtifactMember| match (&member.source, &remote.source) {
        (
            PortableSourceIdentity::Revision { identity },
            PortableSourceIdentity::Revision { identity: primary },
        ) => identity.repository == primary.repository && identity.revision == primary.revision,
        _ => false,
    };
    let mut expected = members
        .iter()
        .filter(|member| member.role == ArtifactMemberRole::Primary || same_snapshot(member))
        .flat_map(|member| member.files.iter())
        .filter_map(|file| {
            file.relative_path
                .strip_prefix(prefix)
                .ok()
                .and_then(|relative| {
                    (!relative.as_os_str().is_empty()).then(|| PortableArtifactFile {
                        relative_path: relative.to_path_buf(),
                        size_bytes: file.size_bytes,
                        sha256: file.sha256.clone(),
                    })
                })
        })
        .collect::<Vec<_>>();
    expected.sort();
    expected.dedup();
    if expected.is_empty() || actual != expected {
        return Err(incomplete(
            "training base bytes differ from selected pinned publisher files",
        ));
    }
    Ok(())
}

// The full publisher snapshot includes documentation and example art. Compare the model
// files against their exact pinned records.
fn is_ideogram_snapshot_documentation(path: &Path) -> bool {
    [".gitattributes", "README.md", "magic_prompt_lora/README.md"]
        .into_iter()
        .any(|name| path == Path::new(name))
        || (path.starts_with("assets")
            && matches!(
                path.extension().and_then(std::ffi::OsStr::to_str),
                Some("svg" | "webp")
            ))
}

/// The variant a model slot's binding freezes: the job's admitted selection
/// ([`admitted_runtime_variant`], shared with the worker's portable guard: the training plan's
/// tier, a prompt expansion's `peTier`, else the request's explicit tier), else the tier the worker
/// would run for an unselected image request.
fn slot_requested_variant(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    slot: &str,
    entry: &Value,
    training: Option<&TrainingBaseSelection>,
    options: &RouteOptionFacts,
) -> Option<String> {
    let model_id = entry.get("id").and_then(Value::as_str).unwrap_or_default();
    training
        .map(|selection| selection.tier.clone())
        .or_else(|| {
            (*job_type == JobType::PromptRefine && slot == "modelManifestEntry")
                .then(|| {
                    admitted_runtime_variant(job_type, payload, slot, model_id)
                        .ok()
                        .flatten()
                })
                .flatten()
                .or_else(|| {
                    options
                        .requested_runtime_variant(payload.get("variant").and_then(Value::as_str))
                })
        })
        .or_else(|| implicit_standard_tier_variant(state, job_type, slot, entry))
}

/// The tier an image request that names none runs, so the binding freezes that tier rather than
/// the catalog's default DOWNLOAD (the smallest install, often q4). For a standard quant-tier model
/// the worker's implicit choice is the app-wide q8 default clamped up to `mlx.minQualityTier`,
/// falling back q8 → bf16 → q4 to a tier that is installed (`tier_resolver::preferred_tier` and
/// `standard_tier_subdir`). `None` when the request is not such an image, or no tier is installed
/// on this host, which keeps the catalog default download.
fn implicit_standard_tier_variant(
    state: &AppState,
    job_type: &JobType,
    slot: &str,
    entry: &Value,
) -> Option<String> {
    if slot != "modelManifestEntry"
        || !matches!(
            job_type,
            JobType::ImageGenerate | JobType::ImageEdit | JobType::ImageDetail
        )
    {
        return None;
    }
    let model_id = entry.get("id").and_then(Value::as_str)?;
    let builtin = sceneworks_core::registry::builtin_model_spec(model_id);
    let mlx = builtin
        .and_then(|spec| spec.product.fields.get("mlx"))
        .or_else(|| entry.get("mlx"));
    if mlx
        .and_then(|mlx| mlx.get("standardTierLayout"))
        .and_then(Value::as_bool)
        != Some(true)
    {
        return None;
    }
    let rank = |tier: &str| match tier {
        "bf16" => 3,
        "q8" => 2,
        "q4" => 1,
        _ => 0,
    };
    let preferred = entry
        .pointer("/mlx/minQualityTier")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|floor| rank(floor) > rank("q8"))
        .unwrap_or("q8");
    let installed = crate::models::installed_variant_keys(entry, &state.settings.data_dir);
    [preferred, "q8", "bf16", "q4"]
        .into_iter()
        .find(|tier| installed.iter().any(|variant| variant == tier))
        .map(str::to_owned)
}

// The slot capture receives one explicit value for each independent source policy dimension.
#[allow(clippy::too_many_arguments)]
async fn capture_model_slot(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
    slot: &str,
    entry: &Value,
    backend: &str,
    platform: &str,
    authored_hash: &str,
    authored_options: &RouteOptionFacts,
    route_options: &RouteOptionFacts,
    owns_request_overlays: bool,
    selected_sources: &[SelectedRouteSource],
    source_claims: &[PortableSourceClaim],
    frozen_model: Option<&PortableModelBinding>,
) -> Result<PortableModelBinding, ApiError> {
    let model_id = entry
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())
        .ok_or_else(|| incomplete(format!("{slot} has no canonical model id")))?;
    let training = training_base_selection(job_type, payload, model_id)?;
    let requested_variant = slot_requested_variant(
        state,
        job_type,
        payload,
        slot,
        entry,
        training.as_ref(),
        route_options,
    );
    let artifact_options = route_options
        .artifact_selection(authored_options, Some(model_id))
        .map_err(incomplete)?
        .for_job(job_type, Some(model_id));
    let selected = selected_portable_model_artifact_closure_resolved(
        entry,
        backend,
        platform,
        requested_variant.as_deref(),
        payload,
        &artifact_options,
    )
    .map_err(incomplete)?;
    let downloads = selected
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|download| is_supported_model_download(download))
        .collect::<Vec<_>>();
    let utility_local_selection = if matches!(
        job_type,
        JobType::DatasetAnalysis | JobType::TrainingCaption
    ) && slot == "modelManifestEntries/0"
        && model_id != sceneworks_core::loop_utility::MODEL_ID
    {
        payload
            .get("modelNameOrPath")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|selection| !selection.is_empty())
            .filter(|selection| {
                crate::model_sources::app_managed_utility_path_exists(
                    &state.settings.data_dir,
                    selection,
                ) || !downloads.iter().any(|download| {
                    !is_co_requisite_download(download)
                        && download.get("repo").and_then(Value::as_str) == Some(*selection)
                })
            })
            .map(|selection| selected_utility_model_path(state, selection))
            .transpose()?
    } else {
        None
    };
    let mut members = Vec::new();
    let variant;
    let tier;
    let local_plan_primary = entry.pointer("/importPlan/checkpointId").is_some()
        && downloads
            .iter()
            .all(|download| is_co_requisite_download(download));
    if downloads.is_empty() || local_plan_primary {
        if frozen_model.is_none() {
            let registered = crate::models::resolve_model_manifest_entry(state, model_id).await?;
            let registered = registered_with_selected_components(registered, entry, payload)
                .map_err(incomplete)?;
            if registered.as_object().is_none_or(JsonObject::is_empty)
                || [
                    "downloads",
                    "conditionalComponents",
                    "paths",
                    "modelPath",
                    "installedPath",
                    "components",
                    "importPlan",
                ]
                .into_iter()
                .any(|key| entry.get(key) != registered.get(key))
            {
                return Err(incomplete(format!(
                    "{slot} local source differs from server model registration"
                )));
            }
        }
        let mut local = capture_local_model_entry_offloaded(state, entry, slot).await?;
        if let Some(training) = &training {
            let selected = capture_local_source_files_offloaded(
                state,
                &training.path,
                &allowed_local_roots(state),
            )
            .await?;
            if local
                .iter()
                .find(|member| member.role == ArtifactMemberRole::Primary)
                .is_none_or(|primary| primary.files != selected)
            {
                return Err(incomplete(
                    "training plan base path differs from its verified imported source",
                ));
            }
        }
        if let Some(training) = &training {
            if let Some(primary) = local
                .iter_mut()
                .find(|member| member.role == ArtifactMemberRole::Primary)
            {
                primary.tier = Some(training.tier.clone());
            }
        }
        members.extend(local);
        // A managed imported checkpoint supplies its own transformer. Its manifest downloads
        // name the publisher components that the plan reads alongside that local primary.
        for (index, download) in downloads.iter().enumerate() {
            members.push(
                capture_download_member(
                    state,
                    download,
                    ArtifactMemberRole::CoRequisite,
                    Some(format!("{slot}/downloads/{index}")),
                )
                .await?,
            );
        }
        variant = requested_variant.unwrap_or_else(|| "local".to_owned());
        tier = training.as_ref().map(|training| training.tier.clone());
    } else {
        let primary = downloads
            .iter()
            .find(|download| !is_co_requisite_download(download))
            .ok_or_else(|| incomplete(format!("{slot} has no selected primary download")))?;
        variant = primary
            .get("variant")
            .and_then(Value::as_str)
            .unwrap_or("default")
            .to_owned();
        tier = Some(variant.clone());
        let produced_training = training.as_ref().is_some_and(|training| {
            let expected = state
                .settings
                .data_dir
                .join("models")
                .join("mlx")
                .join(model_id);
            matches!(
                (std::fs::canonicalize(&training.path), std::fs::canonicalize(expected)),
                (Ok(actual), Ok(expected)) if actual == expected
            )
        });
        if produced_training {
            verify_produced_local_source_offloaded(state, entry, &training.as_ref().unwrap().path)
                .await?;
        }
        for (index, download) in downloads.iter().enumerate() {
            let role = if is_co_requisite_download(download) {
                ArtifactMemberRole::CoRequisite
            } else {
                ArtifactMemberRole::Primary
            };
            if role == ArtifactMemberRole::Primary && utility_local_selection.is_some() {
                continue;
            }
            let component_id =
                (role != ArtifactMemberRole::Primary).then(|| format!("{slot}/downloads/{index}"));
            members.push(
                if role == ArtifactMemberRole::Primary && produced_training {
                    capture_local_member_offloaded(
                        state,
                        &training.as_ref().unwrap().path,
                        &allowed_local_roots(state),
                        role,
                        component_id,
                        tier.clone(),
                    )
                    .await?
                } else if role == ArtifactMemberRole::Primary
                    && *job_type == JobType::ModelConvert
                    && download.get("revision").is_none()
                {
                    capture_uncataloged_convert_source(state, payload, download, frozen_model)
                        .await?
                } else {
                    capture_download_member(state, download, role, component_id).await?
                },
            );
        }
        if !produced_training {
            if let Some(training) = &training {
                verify_training_primary_path(state, model_id, training, primary, &members).await?;
            }
        }
    }
    if let Some(path) = selected_primary_override(
        authored_options,
        entry,
        owns_request_overlays,
        training.is_some(),
    ) {
        let files =
            capture_local_source_files_offloaded(state, &path, &allowed_local_roots(state)).await?;
        let primary = members
            .iter_mut()
            .find(|member| member.role == ArtifactMemberRole::Primary)
            .ok_or_else(|| incomplete(format!("{slot} has no primary source to override")))?;
        if matches_pinned_closure(&files, &primary.files) {
            // This host can locate the exact publisher bytes under a different approved root.
            // The portable identity remains the trusted immutable revision.
        } else if (if path.is_file() {
            path.parent().unwrap_or(&path)
        } else {
            &path
        })
        .join(".sceneworks-produced-artifact.json")
        .is_file()
        {
            verify_produced_local_source_offloaded(state, entry, &path).await?;
            *primary = capture_local_member_offloaded(
                state,
                &path,
                &allowed_local_roots(state),
                ArtifactMemberRole::Primary,
                None,
                tier.clone(),
            )
            .await?;
        } else {
            return Err(incomplete(format!(
                "{slot} override is neither pinned publisher bytes nor a verified produced source"
            )));
        }
    }
    // The utility loader opens the top-level path. Capture that source before any superseded
    // catalog primary metadata lookup; publisher co-requisites above remain frozen separately.
    if let Some(selected) = utility_local_selection {
        let mut roots = allowed_local_roots(state);
        roots.push(
            sceneworks_core::hf_home::model_source_library(&state.settings.data_dir)
                .root()
                .to_path_buf(),
        );
        let local = capture_local_member_offloaded(
            state,
            &selected,
            &roots,
            ArtifactMemberRole::Primary,
            None,
            tier.clone(),
        )
        .await?;
        if let Some(primary) = members
            .iter_mut()
            .find(|member| member.role == ArtifactMemberRole::Primary)
        {
            *primary = local;
        } else {
            members.push(local);
        }
    }
    // The first model carrier owns selected request adapters and controls. Other carriers retain
    // their own component closures but never duplicate an adapter under a second logical slot.
    if owns_request_overlays {
        members.extend(capture_selected_request_overlays_offloaded(state, payload).await?);
    }
    for source in selected_sources
        .iter()
        .filter(|source| source.model_slot == slot)
    {
        let mut member = match &source.source {
            SelectedSourceLocation::ManifestDownload(download) => {
                capture_download_member(
                    state,
                    download,
                    source.role.clone(),
                    Some(source.component_id.clone()),
                )
                .await?
            }
            SelectedSourceLocation::LocalPath(path) => {
                capture_local_member_offloaded(
                    state,
                    Path::new(path),
                    &allowed_local_roots(state),
                    source.role.clone(),
                    Some(source.component_id.clone()),
                    source.selected_tier.clone(),
                )
                .await?
            }
            SelectedSourceLocation::SelectedTextEncoder { path, source_kind } => {
                capture_selected_text_encoder_member_offloaded(state, path, source_kind).await?
            }
            SelectedSourceLocation::OperatorCachedRepo(source_id) => {
                let claims = frozen_worker_claims(
                    frozen_model,
                    &source.role,
                    &source.component_id,
                    source_claims,
                )?;
                capture_worker_source_member(
                    state,
                    source_id,
                    source.role.clone(),
                    source.component_id.clone(),
                    &claims,
                )
                .await?
            }
            SelectedSourceLocation::PreferredWorkerClaim {
                preferred_id,
                fallback_id,
            } => {
                let selected_id = select_preferred_source_id(
                    frozen_model,
                    &source.role,
                    &source.component_id,
                    preferred_id,
                    fallback_id,
                    source_claims,
                )?;
                let claims = frozen_worker_claims(
                    frozen_model,
                    &source.role,
                    &source.component_id,
                    source_claims,
                )?;
                capture_worker_source_member(
                    state,
                    &selected_id,
                    source.role.clone(),
                    source.component_id.clone(),
                    &claims,
                )
                .await?
            }
            SelectedSourceLocation::ConversionBorrow {
                repo,
                preferred_subdir,
            } => {
                capture_conversion_borrow_member(
                    state,
                    repo,
                    preferred_subdir.as_deref(),
                    source.role.clone(),
                    source.component_id.clone(),
                    source_claims,
                    frozen_model,
                )
                .await?
            }
            SelectedSourceLocation::DynamicHfRepo(repo) => {
                let revision = match frozen_revision_for_source(
                    frozen_model,
                    &source.role,
                    &source.component_id,
                    repo,
                )? {
                    Some(revision) => revision,
                    None => resolve_dynamic_hf_revision(state, repo, "main").await?,
                };
                capture_dynamic_detail_file(
                    state,
                    repo,
                    &revision,
                    source.role.clone(),
                    source.component_id.clone(),
                )
                .await?
            }
            SelectedSourceLocation::DynamicHfRef {
                repo,
                reference,
                files,
            } => {
                let revision = match frozen_revision_for_source(
                    frozen_model,
                    &source.role,
                    &source.component_id,
                    repo,
                )? {
                    Some(revision) => revision,
                    None => resolve_dynamic_hf_revision(state, repo, reference).await?,
                };
                let download = serde_json::json!({
                    "provider":"huggingface",
                    "repo":repo,
                    "revision":revision,
                    "files":files
                });
                capture_download_member(
                    state,
                    &download,
                    source.role.clone(),
                    Some(source.component_id.clone()),
                )
                .await?
            }
            SelectedSourceLocation::DynamicHfFiles {
                repo,
                reference,
                files,
            } => {
                let revision = match frozen_revision_for_source(
                    frozen_model,
                    &source.role,
                    &source.component_id,
                    repo,
                )? {
                    Some(revision) => revision,
                    None => resolve_dynamic_hf_revision(state, repo, reference).await?,
                };
                let download = serde_json::json!({
                    "provider":"huggingface",
                    "repo":repo,
                    "revision":revision,
                    "files":files
                });
                capture_download_member(
                    state,
                    &download,
                    source.role.clone(),
                    Some(source.component_id.clone()),
                )
                .await?
            }
            SelectedSourceLocation::OperatorOverrideOrManifest { source_id, default } => {
                let frozen_source =
                    frozen_source_member(frozen_model, &source.role, &source.component_id)?;
                let use_worker_claim = match frozen_source.map(|member| &member.source) {
                    Some(PortableSourceIdentity::WorkerClaim { .. }) => true,
                    Some(PortableSourceIdentity::Revision { .. }) => false,
                    Some(_) => return Err(incomplete("replay auxiliary source kind changed")),
                    None => source_claims
                        .iter()
                        .any(|claim| claim.source_id == *source_id),
                };
                if use_worker_claim {
                    let claims = frozen_worker_claims(
                        frozen_model,
                        &source.role,
                        &source.component_id,
                        source_claims,
                    )?;
                    capture_worker_source_member(
                        state,
                        source_id,
                        source.role.clone(),
                        source.component_id.clone(),
                        &claims,
                    )
                    .await?
                } else {
                    capture_download_member(
                        state,
                        default,
                        source.role.clone(),
                        Some(source.component_id.clone()),
                    )
                    .await?
                }
            }
        };
        if let Some(tier) = &source.selected_tier {
            member.tier = Some(tier.clone());
        }
        member
            .validate()
            .map_err(|error| incomplete(error.to_string()))?;
        members.push(member);
    }
    let binding = PortableModelBinding::new(
        slot,
        model_id,
        backend,
        variant,
        tier,
        authored_hash,
        members,
    )
    .map_err(|error| incomplete(error.to_string()))?;
    let Some(checkpoint_id) = entry
        .pointer("/importPlan/checkpointId")
        .and_then(Value::as_str)
    else {
        return Ok(binding);
    };
    let resolved =
        sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(&state.settings.data_dir)
            .resolve(checkpoint_id)
            .map_err(|error| {
                incomplete(format!("imported checkpoint plan is unavailable: {error}"))
            })?;
    let prefix = format!("{slot}/importPlan/layers/");
    let missing = resolved
        .plan
        .layers
        .iter()
        .filter(|layer| {
            !binding.members.iter().any(|member| {
                member.component_id.as_deref()
                    == Some(format!("{prefix}{}", layer.layer_id).as_str())
            })
        })
        .map(|layer| layer.layer_id.clone())
        .collect::<Vec<_>>();
    if missing.len() > 1 {
        return Err(incomplete("checkpoint plan has missing frozen layers"));
    }
    let checkpoint_plan =
        PortableCheckpointPlan::from_import_plan(&resolved.plan, missing.into_iter().next())
            .map_err(|error| incomplete(error.to_string()))?;
    binding
        .with_checkpoint_plan(checkpoint_plan)
        .map_err(|error| incomplete(error.to_string()))
}

fn matches_pinned_closure(
    actual: &[PortableArtifactFile],
    pinned: &[PortableArtifactFile],
) -> bool {
    let Some(first) = pinned.first() else {
        return false;
    };
    let mut prefix = PathBuf::new();
    let mut candidates = vec![prefix.clone()];
    if let Some(parent) = first.relative_path.parent() {
        for component in parent.components() {
            prefix.push(component.as_os_str());
            candidates.push(prefix.clone());
        }
    }
    candidates.into_iter().any(|prefix| {
        let mut expected = Vec::with_capacity(pinned.len());
        for file in pinned {
            let Ok(relative) = file.relative_path.strip_prefix(&prefix) else {
                return false;
            };
            if relative.as_os_str().is_empty() {
                return false;
            }
            expected.push(PortableArtifactFile {
                relative_path: relative.to_path_buf(),
                size_bytes: file.size_bytes,
                sha256: file.sha256.clone(),
            });
        }
        expected.sort();
        expected == actual
    })
}

async fn capture_dynamic_detail_file(
    state: &AppState,
    repo: &str,
    revision: &str,
    role: ArtifactMemberRole,
    component_id: String,
) -> Result<PortableArtifactMember, ApiError> {
    let files =
        resolve_trusted_pinned_files(state, repo, revision, &["*.safetensors".to_owned()]).await?;
    let file = selected_detail_weight_file(&files)
        .ok_or_else(|| incomplete("custom Detail repository has no selected safetensors file"))?;
    let identity = ArtifactIdentity::pinned(repo, revision, "default")
        .map_err(|error| incomplete(error.to_string()))?;
    let member = PortableArtifactMember {
        role,
        component_id: Some(component_id),
        source: PortableSourceIdentity::Revision { identity },
        tier: Some("default".to_owned()),
        files: vec![file.clone()],
    };
    member
        .validate()
        .map_err(|error| incomplete(error.to_string()))?;
    Ok(member)
}

fn selected_detail_weight_file(files: &[PortableArtifactFile]) -> Option<&PortableArtifactFile> {
    files
        .iter()
        .filter(|file| {
            file.relative_path
                .extension()
                .is_some_and(|extension| extension == "safetensors")
                && file
                    .relative_path
                    .components()
                    .all(|component| !component.as_os_str().to_string_lossy().starts_with('.'))
        })
        .min_by(|a, b| a.relative_path.cmp(&b.relative_path))
}

fn frozen_source_member<'a>(
    model: Option<&'a PortableModelBinding>,
    role: &ArtifactMemberRole,
    component_id: &str,
) -> Result<Option<&'a PortableArtifactMember>, ApiError> {
    model
        .map(|model| {
            model
                .members
                .iter()
                .find(|member| {
                    &member.role == role && member.component_id.as_deref() == Some(component_id)
                })
                .ok_or_else(|| {
                    incomplete(format!(
                        "replay source component {component_id} was not frozen"
                    ))
                })
        })
        .transpose()
}

fn frozen_revision_for_source(
    model: Option<&PortableModelBinding>,
    role: &ArtifactMemberRole,
    component_id: &str,
    repo: &str,
) -> Result<Option<String>, ApiError> {
    let Some(member) = frozen_source_member(model, role, component_id)? else {
        return Ok(None);
    };
    match &member.source {
        PortableSourceIdentity::Revision { identity } if identity.repository == repo => {
            Ok(Some(identity.revision.clone()))
        }
        _ => Err(incomplete(format!(
            "replay source {component_id} changed repository or identity kind"
        ))),
    }
}

fn frozen_worker_claims(
    model: Option<&PortableModelBinding>,
    role: &ArtifactMemberRole,
    component_id: &str,
    claims: &[PortableSourceClaim],
) -> Result<Vec<PortableSourceClaim>, ApiError> {
    let Some(member) = frozen_source_member(model, role, component_id)? else {
        return Ok(claims.to_vec());
    };
    if !matches!(member.source, PortableSourceIdentity::WorkerClaim { .. }) {
        return Err(incomplete(format!(
            "replay source {component_id} is no longer a worker claim"
        )));
    }
    let matching = claims
        .iter()
        .filter(|claim| claim.matches_worker_claim_member(member).is_ok())
        .cloned()
        .collect::<Vec<_>>();
    if matching.is_empty() {
        return Err(incomplete(format!(
            "replay source {component_id} has no matching live worker claim"
        )));
    }
    Ok(matching)
}

fn select_preferred_source_id(
    frozen_model: Option<&PortableModelBinding>,
    role: &ArtifactMemberRole,
    component_id: &str,
    preferred_id: &str,
    fallback_id: &str,
    claims: &[PortableSourceClaim],
) -> Result<String, ApiError> {
    let frozen_source = frozen_source_member(frozen_model, role, component_id)?;
    match frozen_source.map(|member| &member.source) {
        Some(PortableSourceIdentity::WorkerClaim { source_id, .. })
            if source_id == preferred_id || source_id == fallback_id =>
        {
            Ok(source_id.clone())
        }
        Some(_) => Err(incomplete(format!(
            "replay source {component_id} changed preferred identity"
        ))),
        None if claims.iter().any(|claim| claim.source_id == preferred_id) => {
            Ok(preferred_id.to_owned())
        }
        None => Ok(fallback_id.to_owned()),
    }
}

/// Resolve a mutable, user-selected repository to a publisher commit once, at admission.
/// The worker sees only the immutable revision and exact file ledger in its frozen route.
async fn resolve_dynamic_hf_revision(
    state: &AppState,
    repo: &str,
    reference: &str,
) -> Result<String, ApiError> {
    #[cfg(test)]
    if let Some(fixture) = *state.test_hooks.dynamic_hf_revision_override.lock() {
        if let Some(revision) = fixture(repo, reference) {
            sceneworks_core::model_artifacts::validate_immutable_revision(revision)
                .map_err(|error| incomplete(error.to_string()))?;
            return Ok(revision.to_owned());
        }
    }
    let base_url = huggingface_base_url(state);
    #[cfg(test)]
    if !test_network::is_loopback(&base_url) {
        return Err(incomplete(format!(
            "{repo}@{reference}: unit tests never resolve a mutable revision over the network; \
             set test_hooks.dynamic_hf_revision_override"
        )));
    }
    let token = huggingface_token(state)?;
    resolve_dynamic_hf_revision_with_client(
        &state.http_client,
        &base_url,
        token.as_deref(),
        repo,
        reference,
    )
    .await
}

async fn resolve_dynamic_hf_revision_with_client(
    client: &reqwest::Client,
    base_url: &str,
    token: Option<&str>,
    repo: &str,
    reference: &str,
) -> Result<String, ApiError> {
    let repo = sceneworks_core::hf_repo_id::namespaced(repo)
        .map_err(|error| incomplete(format!("custom model repository is invalid: {error}")))?;
    let reference_parts = reference.split('/').collect::<Vec<_>>();
    if reference_parts.is_empty()
        || reference_parts.iter().any(|part| {
            part.is_empty()
                || *part == "."
                || *part == ".."
                || !part
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        })
    {
        return Err(incomplete("custom model reference is invalid"));
    }
    let mut url = reqwest::Url::parse(base_url)
        .map_err(|error| incomplete(format!("Hugging Face endpoint is invalid: {error}")))?;
    {
        let mut parts = url
            .path_segments_mut()
            .map_err(|_| incomplete("Hugging Face endpoint cannot carry model paths"))?;
        parts.pop_if_empty();
        parts.push("api").push("models");
        for segment in repo.split('/') {
            parts.push(segment);
        }
        parts.push("revision").push(reference);
    }
    let expected_origin = url.origin();
    let mut request = client.get(url);
    if let Some(token) = token {
        request = request.bearer_auth(token);
    }
    let mut response = request
        .send()
        .await
        .map_err(|error| incomplete(format!("custom model revision is unavailable: {error}")))?;
    if response.url().origin() != expected_origin {
        return Err(incomplete(
            "custom model revision metadata left the authorized endpoint",
        ));
    }
    if !response.status().is_success() {
        return Err(incomplete(format!(
            "custom model revision lookup failed with status {}",
            response.status()
        )));
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| incomplete(format!("custom model revision response failed: {error}")))?
    {
        if bytes.len().saturating_add(chunk.len()) > 1_048_576 {
            return Err(incomplete("custom model revision response exceeds one MiB"));
        }
        bytes.extend_from_slice(&chunk);
    }
    let value: Value = serde_json::from_slice(&bytes).map_err(|error| {
        incomplete(format!(
            "custom model revision response is invalid: {error}"
        ))
    })?;
    let revision = value
        .get("sha")
        .and_then(Value::as_str)
        .ok_or_else(|| incomplete("custom model revision response has no commit SHA"))?;
    sceneworks_core::model_artifacts::validate_immutable_revision(revision)
        .map_err(|error| incomplete(error.to_string()))?;
    Ok(revision.to_owned())
}

fn capture_local_member(
    cache: &VerifiedSourceCache,
    path: &Path,
    allowed_roots: &[PathBuf],
    role: ArtifactMemberRole,
    component_id: Option<String>,
    tier: Option<String>,
) -> Result<PortableArtifactMember, ApiError> {
    let files = capture_local_source_files(cache, path, allowed_roots)?;
    let digest = portable_closure_sha256(&files).map_err(|error| incomplete(error.to_string()))?;
    let member = PortableArtifactMember {
        role,
        component_id,
        source: PortableSourceIdentity::Digest { sha256: digest },
        tier,
        files,
    };
    member
        .validate()
        .map_err(|error| incomplete(error.to_string()))?;
    Ok(member)
}

async fn capture_local_member_offloaded(
    state: &AppState,
    path: &Path,
    allowed_roots: &[PathBuf],
    role: ArtifactMemberRole,
    component_id: Option<String>,
    tier: Option<String>,
) -> Result<PortableArtifactMember, ApiError> {
    let cache = verified_source_cache(state);
    let path = path.to_path_buf();
    let allowed_roots = allowed_roots.to_vec();
    blocking_source_capture(move || {
        capture_local_member(&cache, &path, &allowed_roots, role, component_id, tier)
    })
    .await
}

fn capture_selected_text_encoder_member(
    state: &AppState,
    path: &str,
    source_kind: &str,
) -> Result<PortableArtifactMember, ApiError> {
    let selected = Path::new(path);
    let roots = allowed_local_roots(state);
    let cache = verified_source_cache(state);
    let mut files = match source_kind {
        "directory" if selected.is_dir() => capture_local_source_files(&cache, selected, &roots)?,
        "file" if selected.is_file() => {
            // A File encoder reads its sibling behavior config. Its tokenizer comes from the
            // already-bound base; a complete snapshot instead carries its own tokenizer below.
            let config = selected
                .parent()
                .ok_or_else(|| incomplete("selected text encoder has no parent"))?
                .join("config.json");
            let mut files = capture_local_source_files(&cache, selected, &roots)?;
            files.extend(capture_local_source_files(&cache, &config, &roots)?);
            files
        }
        _ => return Err(incomplete("selected text encoder source kind changed")),
    };
    files.sort();
    files.dedup();
    let digest = portable_closure_sha256(&files).map_err(|error| incomplete(error.to_string()))?;
    let member = PortableArtifactMember {
        role: ArtifactMemberRole::OptionalComponent,
        component_id: Some("selected_text_encoder".to_owned()),
        source: PortableSourceIdentity::Digest { sha256: digest },
        tier: None,
        files,
    };
    member
        .validate()
        .map_err(|error| incomplete(error.to_string()))?;
    Ok(member)
}

async fn capture_selected_text_encoder_member_offloaded(
    state: &AppState,
    path: &str,
    source_kind: &str,
) -> Result<PortableArtifactMember, ApiError> {
    let state = state.clone();
    let path = path.to_owned();
    let source_kind = source_kind.to_owned();
    blocking_source_capture(move || {
        capture_selected_text_encoder_member(&state, &path, &source_kind)
    })
    .await
}

async fn capture_worker_source_member(
    state: &AppState,
    source_id: &str,
    role: ArtifactMemberRole,
    component_id: String,
    claims: &[PortableSourceClaim],
) -> Result<PortableArtifactMember, ApiError> {
    let mut selected = claims.iter().filter(|claim| claim.source_id == source_id);
    let claim = selected.next().ok_or_else(|| {
        incomplete(format!(
            "selected source {source_id} has no fresh worker claim"
        ))
    })?;
    claim
        .validate()
        .map_err(|error| incomplete(error.to_string()))?;
    if selected.any(|other| other != claim) {
        return Err(incomplete(format!(
            "selected source {source_id} has ambiguous worker identities"
        )));
    }
    match &claim.provenance {
        PortableSourceProvenance::PinnedRepo {
            repository,
            revision,
        } => {
            let shipped = sceneworks_core::control_weights::shipped_auxiliary_source(source_id)
                .ok_or_else(|| {
                    incomplete(format!(
                        "selected source {source_id} has no server-owned pinned declaration"
                    ))
                })?;
            if repository != shipped.repo || revision != shipped.revision {
                return Err(incomplete(format!(
                    "selected source {source_id} differs from the pinned declaration"
                )));
            }
            verify_pinned_worker_claim(state, claim, shipped.files).await?;
        }
        PortableSourceProvenance::OperatorOverride => {
            if source_id == "sdxl_detail_tile_control"
                || (source_id != "ltx_amoral_gemma_3_12b"
                    && source_id != "ltx_training_gemma_override"
                    && source_id != "ltx_training_text_encoder"
                    && sceneworks_core::control_weights::shipped_auxiliary_source(source_id)
                        .is_none())
            {
                return Err(incomplete(format!(
                    "selected source {source_id} has no authorized operator override"
                )));
            }
        }
    }
    let member = PortableArtifactMember {
        role,
        component_id: Some(component_id),
        source: PortableSourceIdentity::WorkerClaim {
            source_id: claim.source_id.clone(),
            provenance: claim.provenance.clone(),
            closure_sha256: claim.closure_sha256.clone(),
        },
        tier: None,
        files: claim.files.clone(),
    };
    member
        .validate()
        .map_err(|error| incomplete(error.to_string()))?;
    Ok(member)
}

/// The worker claim uses paths relative to its selected file/directory. Rebase that exact ledger
/// under the immutable publisher subtree and require every claimed file and declared loader file
/// to match trusted metadata. Extra files cannot silently inherit the publisher identity.
async fn verify_pinned_worker_claim(
    state: &AppState,
    claim: &PortableSourceClaim,
    required_paths: &[&str],
) -> Result<(), ApiError> {
    let PortableSourceProvenance::PinnedRepo {
        repository,
        revision,
    } = &claim.provenance
    else {
        return Err(incomplete(
            "pinned worker claim has no publisher provenance",
        ));
    };
    let parent = common_parent(required_paths)?;
    let mut selectors = Vec::with_capacity(claim.files.len());
    for file in &claim.files {
        let candidate = parent.join(&file.relative_path);
        let path = candidate
            .to_str()
            .ok_or_else(|| incomplete("worker source file path is not portable UTF-8"))?;
        selectors.push(path.to_owned());
    }
    for required in required_paths {
        if !selectors.iter().any(|path| {
            sceneworks_core::model_artifacts::artifact_selection::pattern_matches(required, path)
        }) {
            return Err(incomplete(format!(
                "pinned worker source is missing required file {required}"
            )));
        }
    }
    let remote = resolve_trusted_pinned_files(state, repository, revision, &selectors).await?;
    let actual = selectors
        .iter()
        .zip(&claim.files)
        .map(|(path, file)| PortableArtifactFile {
            relative_path: PathBuf::from(path),
            size_bytes: file.size_bytes,
            sha256: file.sha256.clone(),
        })
        .collect::<Vec<_>>();
    let mut actual = actual;
    actual.sort();
    if actual != remote {
        return Err(incomplete(
            "worker source bytes differ from the pinned publisher",
        ));
    }
    Ok(())
}

/// Select the exact installed FLUX.2 Klein base tier the converter will borrow. Claims are
/// authenticated worker inventory, but their hashes still need publisher proof for this
/// request-selected repository and immutable revision. A different worker may claim the job only
/// if it advertises the same frozen source ID and file ledger.
async fn capture_conversion_borrow_member(
    state: &AppState,
    repo: &str,
    preferred_subdir: Option<&str>,
    role: ArtifactMemberRole,
    component_id: String,
    claims: &[PortableSourceClaim],
    frozen_model: Option<&PortableModelBinding>,
) -> Result<PortableArtifactMember, ApiError> {
    let repo = sceneworks_core::hf_repo_id::namespaced(repo)
        .map_err(|error| incomplete(format!("conversion base repository is invalid: {error}")))?;
    let tiers = if let Some(preferred) = preferred_subdir.filter(|tier| !tier.is_empty()) {
        let mut tiers = vec![preferred];
        for fallback in ["bf16", "q8", "q4"] {
            if !tiers.contains(&fallback) {
                tiers.push(fallback);
            }
        }
        tiers
    } else {
        vec!["root"]
    };
    let allowed = |claim: &PortableSourceClaim| {
        let (claim_repo, revision, tier) =
            sceneworks_core::portable_sources::parse_flux2_convert_base_claim_id(&claim.source_id)?;
        let PortableSourceProvenance::PinnedRepo {
            repository,
            revision: provenance_revision,
        } = &claim.provenance
        else {
            return None;
        };
        (claim_repo == repo && repository == repo && revision == provenance_revision)
            .then(|| tiers.iter().position(|candidate| *candidate == tier))
            .flatten()
    };
    let chosen = if let Some(member) = frozen_source_member(frozen_model, &role, &component_id)? {
        claims
            .iter()
            .find(|claim| {
                allowed(claim).is_some() && claim.matches_worker_claim_member(member).is_ok()
            })
            .ok_or_else(|| incomplete("frozen conversion base has no matching live worker claim"))?
    } else {
        let mut candidates = claims
            .iter()
            .filter_map(|claim| allowed(claim).map(|priority| (claim, priority)))
            .collect::<Vec<_>>();
        candidates.sort_by(|(left, left_priority), (right, right_priority)| {
            left_priority
                .cmp(right_priority)
                .then_with(|| left.source_id.cmp(&right.source_id))
                .then_with(|| left.closure_sha256.cmp(&right.closure_sha256))
        });
        candidates
            .first()
            .map(|(claim, _)| *claim)
            .ok_or_else(|| incomplete("conversion base has no fresh installed tier claim"))?
    };
    chosen
        .validate()
        .map_err(|error| incomplete(error.to_string()))?;
    let (_, revision, tier) =
        sceneworks_core::portable_sources::parse_flux2_convert_base_claim_id(&chosen.source_id)
            .ok_or_else(|| incomplete("conversion base worker claim ID is invalid"))?;
    verify_conversion_borrow_claim(state, chosen, repo, revision, tier).await?;
    let member = PortableArtifactMember {
        role,
        component_id: Some(component_id),
        source: PortableSourceIdentity::WorkerClaim {
            source_id: chosen.source_id.clone(),
            provenance: chosen.provenance.clone(),
            closure_sha256: chosen.closure_sha256.clone(),
        },
        tier: Some(tier.to_owned()),
        files: chosen.files.clone(),
    };
    member
        .validate()
        .map_err(|error| incomplete(error.to_string()))?;
    Ok(member)
}

async fn verify_conversion_borrow_claim(
    state: &AppState,
    claim: &PortableSourceClaim,
    repo: &str,
    revision: &str,
    tier: &str,
) -> Result<(), ApiError> {
    let prefix = if tier == "root" {
        String::new()
    } else {
        format!("{tier}/")
    };
    let selectors =
        ["tokenizer/*", "text_encoder/*", "vae/*"].map(|selector| format!("{prefix}{selector}"));
    let remote = resolve_trusted_pinned_files(state, repo, revision, &selectors).await?;
    let mut normalized = remote
        .into_iter()
        .map(|mut file| {
            file.relative_path = file
                .relative_path
                .strip_prefix(&prefix)
                .map_err(|_| incomplete("conversion base file escaped selected tier"))?
                .to_path_buf();
            Ok(file)
        })
        .collect::<Result<Vec<PortableArtifactFile>, ApiError>>()?;
    normalized.sort();
    if normalized != claim.files {
        return Err(incomplete(
            "conversion base worker bytes differ from selected pinned tier",
        ));
    }
    Ok(())
}

fn common_parent(paths: &[&str]) -> Result<PathBuf, ApiError> {
    let first = paths
        .first()
        .ok_or_else(|| incomplete("pinned source declares no required files"))?;
    let mut parent = Path::new(first)
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .to_path_buf();
    for path in &paths[1..] {
        while !Path::new(path).starts_with(&parent) {
            if !parent.pop() {
                break;
            }
        }
    }
    Ok(parent)
}

/// Resolve the utility loader's authored model selection under an app-managed root.
fn selected_utility_model_path(state: &AppState, selection: &str) -> Result<PathBuf, ApiError> {
    // Match the worker's repository-first resolution. A missing repository snapshot must
    // never be reinterpreted as a local relative directory.
    let parts = selection.split('/').collect::<Vec<_>>();
    let repository = parts.len() == 2
        && parts
            .iter()
            .all(|part| !part.is_empty() && *part != "." && *part != ".." && !part.contains('\\'));
    if repository
        && !crate::model_sources::app_managed_utility_path_exists(
            &state.settings.data_dir,
            selection,
        )
    {
        let library = sceneworks_core::hf_home::model_source_library(&state.settings.data_dir);
        let resolver = ModelArtifactResolver::new(library);
        return resolver
            .discover_source_snapshot(selection, None)
            .map(|(_, snapshot)| snapshot)
            .map_err(|error| {
                incomplete(format!("selected utility snapshot is unavailable: {error}"))
            });
    }
    let path = PathBuf::from(selection);
    let path = if path.is_absolute() {
        path
    } else {
        state.settings.data_dir.join(path)
    };
    if !path.is_dir() {
        return Err(incomplete(
            "selected utility model must be an installed snapshot directory",
        ));
    }
    Ok(path)
}

/// Loader precedence for a request-owned source override. The chosen path is captured as a
/// content digest before enqueue, rather than silently retaining the catalog's HF primary.
fn selected_primary_override(
    authored_options: &RouteOptionFacts,
    entry: &Value,
    owns_request_overlays: bool,
    is_training_base: bool,
) -> Option<PathBuf> {
    if is_training_base {
        return None;
    }
    let selected_path =
        if owns_request_overlays && !matches!(authored_options.model_path, RouteField::Absent) {
            match &authored_options.model_path {
                RouteField::Valid(path) => Some(path.as_str()),
                _ => None,
            }
        } else {
            entry.get("modelPath").and_then(Value::as_str)
        };
    selected_path
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
}

/// An uncataloged conversion source is intentionally accepted by the existing API. Resolve its
/// mutable HEAD once and freeze the complete publisher tree that the conversion worker may read.
/// Replay uses the original revision, so an unrelated HEAD move cannot replace or reject it.
async fn capture_uncataloged_convert_source(
    state: &AppState,
    payload: &JsonObject,
    download: &Value,
    frozen_model: Option<&PortableModelBinding>,
) -> Result<PortableArtifactMember, ApiError> {
    let repo = required_download_string(download, "repo")?;
    let revision = if let Some(model) = frozen_model {
        let primary = model
            .members
            .iter()
            .find(|member| member.role == ArtifactMemberRole::Primary)
            .ok_or_else(|| incomplete("frozen conversion has no primary source"))?;
        match &primary.source {
            PortableSourceIdentity::Revision { identity } if identity.repository == repo => {
                identity.revision.clone()
            }
            _ => return Err(incomplete("frozen conversion repository has changed")),
        }
    } else {
        resolve_dynamic_hf_revision(state, repo, "main").await?
    };
    let converter = payload
        .get("converter")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let source_file = payload.get("sourceFile").and_then(Value::as_str);
    let selectors =
        sceneworks_core::portable_convert_sources::portable_convert_primary_file_selectors(
            converter,
            source_file,
        )
        .map_err(incomplete)?;
    let pinned = serde_json::json!({
        "provider":"huggingface",
        "repo":repo,
        "revision":revision,
        "files":selectors
    });
    capture_download_member(state, &pinned, ArtifactMemberRole::Primary, None).await
}

pub(crate) fn installed_detector_file(
    data_dir: &Path,
    weight: &sceneworks_core::managed_file::ManagedFileIdentity,
) -> Result<Vec<PortableArtifactFile>, ApiError> {
    weight.verify_installed(data_dir).map_err(|error| {
        incomplete(format!(
            "{} {}/{}: {error}",
            sceneworks_core::image_ai_analysis::INSTALL_MESSAGE,
            weight.repo,
            weight.file
        ))
    })?;
    Ok(vec![PortableArtifactFile {
        relative_path: PathBuf::from(&weight.file),
        size_bytes: weight.bytes,
        sha256: format!("sha256:{}", weight.sha256),
    }])
}

async fn capture_download_member(
    state: &AppState,
    download: &Value,
    role: ArtifactMemberRole,
    component_id: Option<String>,
) -> Result<PortableArtifactMember, ApiError> {
    let repo = required_download_string(download, "repo")?;
    let revision = required_download_string(download, "revision")?;
    let variant = download
        .get("variant")
        .and_then(Value::as_str)
        .unwrap_or("default");
    let identity = ArtifactIdentity::pinned(repo, revision, variant)
        .map_err(|error| incomplete(error.to_string()))?;
    let mut selectors = download
        .get("files")
        .and_then(Value::as_array)
        .ok_or_else(|| incomplete(format!("{repo} has no file selectors")))?
        .iter()
        .map(|file| {
            file.as_str()
                .filter(|file| !file.trim().is_empty())
                .map(str::to_owned)
                .ok_or_else(|| incomplete(format!("{repo} has an invalid file selector")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if selectors.is_empty() {
        // The model catalog's legacy `files: []` means the selected pinned snapshot as a whole.
        // Resolve that wildcard now; an empty portable closure would leave loader-visible bytes
        // outside the frozen identity.
        selectors.push("*".to_owned());
    }
    let detector = sceneworks_core::image_ai_analysis::detector_weights().and_then(|weights| {
        weights.iter().find(|weight| {
            weight.repo == repo
                && weight.revision == revision
                && selectors.as_slice() == [weight.file.as_str()]
        })
    });
    let files = if let Some(weight) = detector {
        let data_dir = state.settings.data_dir.clone();
        blocking_source_capture(move || installed_detector_file(&data_dir, weight)).await?
    } else {
        let files = resolve_trusted_pinned_files(state, repo, revision, &selectors).await?;
        let local = {
            let state = state.clone();
            let repo = repo.to_owned();
            let revision = revision.to_owned();
            let variant = variant.to_owned();
            let selectors = selectors.clone();
            let pinned = files.clone();
            blocking_source_capture(move || {
                capture_receipted_local_files(
                    &state, &repo, &revision, &variant, &selectors, &pinned,
                )
            })
            .await?
        };
        if local.is_some_and(|local| local != files) {
            return Err(incomplete(format!(
                "installed {repo}@{revision} files differ from the pinned source"
            )));
        }
        files
    };
    let member = PortableArtifactMember {
        role,
        component_id,
        source: PortableSourceIdentity::Revision { identity },
        tier: Some(variant.to_owned()),
        files,
    };
    member
        .validate()
        .map_err(|error| incomplete(error.to_string()))?;
    Ok(member)
}

/// The file selectors a job's binding captures for a catalog download `row`: its `files`, or the
/// whole pinned snapshot (`*`) for the legacy `files: []`. One spelling shared by the binding and
/// the download-time ledger record below, so both key the same ledger.
fn download_row_selectors(row: &Value) -> Option<Vec<String>> {
    let mut selectors = row
        .get("files")?
        .as_array()?
        .iter()
        .map(|file| {
            file.as_str()
                .filter(|file| !file.trim().is_empty())
                .map(str::to_owned)
        })
        .collect::<Option<Vec<_>>>()?;
    if selectors.is_empty() {
        selectors.push("*".to_owned());
    }
    Some(selectors)
}

/// Record this host's trusted pinned-file ledger for a catalog download `row` while the host
/// reaches the hub: a model download starts only then, so a job that later binds the same source
/// (a describe, a caption, a refine) is admitted offline from the persisted ledger. Best-effort:
/// a failure only logs, and the job's own admission fetches or refuses as before.
pub(crate) async fn record_trusted_pinned_files_for_download(state: &AppState, row: &Value) {
    let (Some(repo), Some(revision), Some(selectors)) = (
        row.get("repo").and_then(Value::as_str),
        row.get("revision").and_then(Value::as_str),
        download_row_selectors(row),
    ) else {
        return;
    };
    if let Err(error) = resolve_trusted_pinned_files(state, repo, revision, &selectors).await {
        tracing::info!(repo, revision, detail = %error.detail,
            "the pinned-file ledger was not recorded at download; a later job fetches it");
    }
}

/// Whether this host holds a persisted trusted ledger for `row` (test introspection).
#[cfg(test)]
pub(crate) fn trusted_pinned_ledger_recorded(state: &AppState, row: &Value) -> bool {
    let (Some(repo), Some(revision), Some(selectors)) = (
        row.get("repo").and_then(Value::as_str),
        row.get("revision").and_then(Value::as_str),
        download_row_selectors(row),
    ) else {
        return false;
    };
    let base_url = huggingface_base_url(state);
    let key = trusted_pinned_ledger_key(&base_url, repo, revision, &selectors);
    trusted_pinned_ledger_path(&state.settings.data_dir, &key).is_file()
}

/// Drop this process's cached pinned metadata for `repo`, as an API restart does (test seam).
#[cfg(test)]
pub(crate) fn forget_pinned_metadata_for_test(repo: &str) {
    let marker = format!("\0{repo}\0");
    if let Some(cache) = PINNED_METADATA_CACHE.get() {
        cache
            .lock()
            .unwrap()
            .retain(|key, _| !key.contains(&marker));
    }
}

/// A completed local receipt has no content hashes, so it never substitutes for the immutable
/// upstream file proof. Successful pinned metadata is cacheable: a commit and concrete file
/// selectors cannot change without an upstream integrity failure. It is cached for this process
/// and persisted as the host's trusted pinned-file ledger, so an installed source admitted once
/// online is admitted again after a restart without network; the installed bytes are still
/// rehashed against that ledger by the caller. A revision this host never recorded is refused
/// with a typed error when upstream is unreachable.
async fn resolve_trusted_pinned_files(
    state: &AppState,
    repo: &str,
    revision: &str,
    selectors: &[String],
) -> Result<Vec<PortableArtifactFile>, ApiError> {
    #[cfg(test)]
    {
        let gate = state.test_hooks.pinned_metadata_gate.lock().clone();
        if let Some(mut gate) = gate {
            let _ = gate.wait_for(|open| *open).await;
        }
    }
    #[cfg(test)]
    if let Some(fixture) = state.test_hooks.pinned_metadata_override.lock().clone() {
        return Ok(fixture(repo, revision, selectors));
    }
    let base_url = huggingface_base_url(state);
    let key = trusted_pinned_ledger_key(&base_url, repo, revision, selectors);
    let cache = PINNED_METADATA_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Some(files) = cache
        .lock()
        .map_err(|_| ApiError::internal("Pinned metadata cache is poisoned"))?
        .get(&key)
        .cloned()
    {
        return Ok(files);
    }
    let ledger = TrustedPinnedLedger {
        schema_version: TRUSTED_PINNED_LEDGER_VERSION,
        base_url: base_url.clone(),
        repo: repo.to_owned(),
        revision: revision.to_owned(),
        selectors: selectors.to_vec(),
        files: Vec::new(),
    };
    let ledger_path = trusted_pinned_ledger_path(&state.settings.data_dir, &key);
    let recorded = {
        let (path, ledger) = (ledger_path.clone(), ledger.clone());
        let data_dir = state.settings.data_dir.clone();
        blocking_source_capture(move || {
            Ok(read_trusted_pinned_ledger(&path, &ledger)
                .or_else(|| read_trusted_krea_companions(&data_dir, &ledger)))
        })
        .await?
    };
    let files = if let Some(files) = recorded {
        files
    } else {
        let files = fetch_pinned_hf_files(state, &base_url, repo, revision, selectors)
            .await
            .map_err(|error| {
                incomplete(format!(
                    "{repo}@{revision} has no trusted file ledger on this host and its pinned \
                     metadata could not be fetched: {error}"
                ))
            })?;
        let ledger = TrustedPinnedLedger {
            files: files.clone(),
            ..ledger
        };
        blocking_source_capture(move || {
            if let Err(error) = write_trusted_pinned_ledger(&ledger_path, &ledger) {
                // The process cache still serves this run; only offline reuse after a restart
                // is lost, and that refuses with a typed error rather than trusting less.
                tracing::warn!(%error, "trusted pinned-file ledger could not be persisted");
            }
            Ok(())
        })
        .await?;
        files
    };
    let mut cache = cache
        .lock()
        .map_err(|_| ApiError::internal("Pinned metadata cache is poisoned"))?;
    if cache.len() >= MAX_PINNED_METADATA_CACHE_ENTRIES {
        cache.pop_first();
    }
    cache.insert(key, files.clone());
    Ok(files)
}

/// The one upstream request for a pinned revision's file ledger (tree listing plus remote hashes
/// of non-LFS files).
async fn fetch_pinned_hf_files(
    state: &AppState,
    base_url: &str,
    repo: &str,
    revision: &str,
    selectors: &[String],
) -> Result<Vec<PortableArtifactFile>, String> {
    #[cfg(test)]
    if let Some(remote) = state.test_hooks.pinned_metadata_remote.lock().clone() {
        return remote(repo, revision, selectors);
    }
    #[cfg(test)]
    if !test_network::is_loopback(base_url) {
        return test_network::offline_pinned_files(repo, revision, selectors);
    }
    let credential = huggingface_token(state).map_err(|error| error.detail)?;
    resolve_pinned_hf_files(
        &state.http_client,
        base_url,
        credential.as_deref(),
        repo,
        revision,
        selectors,
    )
    .await
    .map_err(|error| error.to_string())
}

/// Unit tests never reach Hugging Face. A test that needs exact upstream metadata installs a
/// `pinned_metadata_remote`/`pinned_metadata_override` hook or a loopback stub server
/// (`SCENEWORKS_HUGGINGFACE_BASE_URL`); every other admission gets a deterministic offline
/// ledger built from the request's own selectors, so a suite run is independent of the network,
/// its latency and its rate limits.
#[cfg(test)]
mod selected_component_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_import_is_compared_with_the_package_its_request_selected() {
        let mut entry = json!({"id":"serenity","type":"image","family":"moss-image",
            "baseModel":"moss_image_base","policyModel":"moss_image_base"});
        sceneworks_core::checkpoint_loader::apply_bound_base_defaults(
            entry.as_object_mut().unwrap(),
        )
        .unwrap();
        let project = |mode: &str| {
            let payload = json!({"model":"serenity","mode":"text_to_image",
                "advanced":{"mossImage":{"acceleration":mode}}});
            registered_with_selected_components(entry.clone(), &entry, payload.as_object().unwrap())
                .unwrap()
        };
        let staged = |value: &Value, id: &str| {
            value["downloads"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row["componentId"] == id)
        };
        assert_eq!(project("off"), entry);
        for (mode, own, other) in [
            ("turbo8_bf16", "moss-dmd-lora", "moss-dmd2-lora"),
            ("dmd2_bf16", "moss-dmd2-lora", "moss-dmd-lora"),
        ] {
            let projected = project(mode);
            assert!(staged(&projected, own), "{mode}");
            assert!(!staged(&projected, other), "{mode}");
            assert_eq!(
                projected["conditionalComponents"],
                entry["conditionalComponents"]
            );
        }
        // The enhancer head is bound whenever installed, also for a request that does not enhance.
        let plain = json!({"model":"serenity","mode":"text_to_image"});
        let stamped = Value::Object(sceneworks_core::moss_image::with_installed_enhancer_head(
            entry.as_object().unwrap().clone(),
            entry.as_object().unwrap(),
            |_| true,
        ));
        assert!(staged(&stamped, "moss-prompt-enhancer-head"));
        let compare = |stamped: &Value, payload: &Value| {
            registered_with_selected_components(
                entry.clone(),
                stamped,
                payload.as_object().unwrap(),
            )
            .unwrap()
        };
        assert_eq!(compare(&stamped, &plain), stamped);
        // A request that enhances without the head bound differs from the registration.
        let enhanced = json!({"model":"serenity","mode":"text_to_image",
            "advanced":{"enhancePrompt":true}});
        assert_ne!(compare(&entry, &enhanced), entry);
        // A forged head row is not echoed: the registered one is compared.
        let mut forged = stamped.clone();
        for row in forged["downloads"].as_array_mut().unwrap() {
            row["repo"] = json!("someone/else");
        }
        assert_ne!(compare(&forged, &plain), forged);
        // Other families keep the row exactly as registered.
        let krea = json!({"id":"mine","policyModel":"krea_2_raw","downloads":[]});
        let same =
            registered_with_selected_components(krea.clone(), &krea, &JsonObject::new()).unwrap();
        assert_eq!(same, krea);
    }
}

#[cfg(test)]
pub(crate) mod test_network {
    use sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile;
    use sha2::{Digest, Sha256};

    pub(crate) fn is_loopback(base_url: &str) -> bool {
        reqwest::Url::parse(base_url).is_ok_and(|url| {
            matches!(
                url.host_str(),
                Some("localhost" | "127.0.0.1" | "[::1]" | "::1")
            )
        })
    }

    /// One concrete file per selector: the selector itself, or for a glob one name that matches
    /// it. Content identity is a digest of the repository, revision and path, so every run and
    /// every host admits the same frozen ledger.
    pub(crate) fn offline_pinned_files(
        repo: &str,
        revision: &str,
        selectors: &[String],
    ) -> Result<Vec<PortableArtifactFile>, String> {
        let mut files = std::collections::BTreeMap::new();
        for selector in selectors {
            let concrete = selector.replace('*', "fixture").replace('?', "x");
            let matches = glob::Pattern::new(selector)
                .map_err(|error| format!("offline fixture selector {selector}: {error}"))?
                .matches(&concrete);
            if !matches {
                return Err(format!(
                    "offline fixture cannot name a file for selector {selector}; install a \
                     pinned_metadata_override"
                ));
            }
            let digest = Sha256::digest(format!("{repo}@{revision}/{concrete}").as_bytes());
            files.insert(
                concrete.clone(),
                PortableArtifactFile {
                    relative_path: concrete.into(),
                    size_bytes: 1 + u64::from(digest[0]),
                    sha256: format!("sha256:{digest:x}"),
                },
            );
        }
        Ok(files.into_values().collect())
    }
}

/// The Hugging Face endpoint for pinned metadata and mutable-revision resolution.
fn huggingface_base_url(state: &AppState) -> String {
    #[cfg(test)]
    {
        state
            .test_hooks
            .huggingface_base_url
            .lock()
            .clone()
            .unwrap_or_else(|| "https://huggingface.co".to_owned())
    }
    #[cfg(not(test))]
    {
        let _ = state;
        std::env::var("SCENEWORKS_HUGGINGFACE_BASE_URL")
            .unwrap_or_else(|_| "https://huggingface.co".to_owned())
    }
}

fn required_download_string<'a>(download: &'a Value, key: &str) -> Result<&'a str, ApiError> {
    download
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| incomplete(format!("selected download has no {key}")))
}

fn huggingface_token(state: &AppState) -> Result<Option<String>, ApiError> {
    let credential =
        sceneworks_core::credentials::CredentialFileStore::new(&state.settings.credentials_dir)
            .load()
            .map_err(|error| {
                incomplete(format!(
                    "Hugging Face credential store is unavailable: {error}"
                ))
            })?
            .remove("huggingface.co")
            .map(|entry| entry.token);
    Ok(credential.or_else(|| std::env::var("HF_TOKEN").ok()))
}

/// Prefer a completed, exact install receipt on this host. The receipt enumerates the concrete
/// files for a pinned revision; each file is verified against its `pinned` ledger entry through
/// the host's hash-once record, so an unchanged install is not read again while a stale size or a
/// substituted file (any stamp change) is rehashed and never inherits the old identity. Without
/// such a receipt, admission consults pinned HF metadata.
fn capture_receipted_local_files(
    state: &AppState,
    repo: &str,
    revision: &str,
    variant: &str,
    selectors: &[String],
    pinned: &[PortableArtifactFile],
) -> Result<Option<Vec<PortableArtifactFile>>, ApiError> {
    let managed = state
        .settings
        .data_dir
        .join("models")
        .join(safe_download_dir(repo))
        .join(".sceneworks-download-complete.json");
    let body = match std::fs::read_to_string(managed) {
        Ok(body) => body,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(incomplete(format!(
                "model install receipt is unreadable: {error}"
            )))
        }
    };
    let receipt: Value = serde_json::from_str(&body)
        .map_err(|error| incomplete(format!("model install receipt is invalid: {error}")))?;
    let rows = receipt
        .get("receipts")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_else(|| std::slice::from_ref(&receipt));
    let matching = rows.iter().find(|row| {
        row.get("repo").and_then(Value::as_str) == Some(repo)
            && row.get("snapshotRevision").and_then(Value::as_str) == Some(revision)
            && row
                .get("variant")
                .and_then(Value::as_str)
                .unwrap_or("default")
                == variant
    });
    let Some(row) = matching else { return Ok(None) };
    let receipt_files = row
        .get("resolvedFiles")
        .and_then(Value::as_array)
        .ok_or_else(|| incomplete("completed model receipt has no resolved files"))?
        .iter()
        .map(|file| {
            file.as_str()
                .map(str::to_owned)
                .ok_or_else(|| incomplete("completed model receipt contains a non-string file"))
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .filter(|file| !sceneworks_core::download_receipt::is_candle_device_format_cache_path(file))
        .collect::<Vec<_>>();
    let mut selected = BTreeSet::new();
    for selector in selectors {
        let matched = receipt_files
            .iter()
            .filter(|path| {
                sceneworks_core::model_artifacts::artifact_selection::pattern_matches(
                    selector, path,
                )
            })
            .collect::<Vec<_>>();
        if matched.is_empty() {
            return Ok(None);
        }
        selected.extend(matched.into_iter().cloned());
    }
    if selected.is_empty() {
        return Ok(None);
    }
    // Legacy/backfilled receipts can omit files that are already in the snapshot (for
    // example .gitattributes in a whole-repository install). The pinned ledger owns the
    // closure: verify those files too rather than rejecting a valid install because its
    // receipt is incomplete. Retain receipt-only files so the caller still rejects extras.
    selected.extend(
        pinned
            .iter()
            .map(|file| file.relative_path.to_string_lossy().replace('\\', "/")),
    );
    let library = sceneworks_core::hf_home::model_source_library(&state.settings.data_dir);
    let allowed = vec![library.root().to_path_buf()];
    let resolver = ModelArtifactResolver::new(library);
    let (_, root) = match resolver.discover_source_snapshot(repo, Some(revision)) {
        Ok(snapshot) => snapshot,
        Err(_) => return Ok(None),
    };
    // Find every missing file before hashing any: the refusal can then name the model and what it
    // lacks, and a torn multi-gigabyte install is refused without reading it.
    let mut present = Vec::with_capacity(selected.len());
    let mut missing = Vec::new();
    for relative in selected {
        let path = confine_artifact_path(&root.join(&relative), &allowed)
            .map_err(|error| incomplete(error.to_string()))?;
        match std::fs::metadata(&path) {
            Ok(metadata) if metadata.is_file() => present.push((relative, path, metadata)),
            Ok(_) => {
                return Err(incomplete(format!(
                    "installed {repo}@{revision} file {relative} is not a regular file"
                )))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => missing.push(relative),
            Err(error) => {
                return Err(incomplete(format!(
                    "installed {repo}@{revision} file {relative} is unavailable: {error}"
                )))
            }
        }
    }
    if !missing.is_empty() {
        return Err(missing_installed_files(repo, revision, &missing));
    }
    let cache = verified_source_cache(state);
    let sized = present
        .iter()
        .map(|(relative, path, metadata)| (path.clone(), metadata.len(), relative.into()))
        .collect::<Vec<_>>();
    with_verification_progress(&sized, |progress| {
        let mut files = Vec::with_capacity(present.len());
        for (relative, path, metadata) in present {
            let cannot_hash =
                |error| incomplete(format!("receipted model file cannot be hashed: {error}"));
            let expected = pinned
                .iter()
                .find(|file| file.relative_path == Path::new(&relative));
            let (sha256, verification) = match expected {
                Some(expected) => match cache.verify(&path, &expected.sha256, &no_cancellation) {
                    Ok(verification) => (expected.sha256.clone(), verification),
                    Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
                        return Err(incomplete(format!(
                            "installed {repo}@{revision} files differ from the pinned source: {relative} does not match its pinned SHA-256"
                        )));
                    }
                    Err(error) => return Err(cannot_hash(error)),
                },
                // A file the ledger does not name fails the caller's comparison; hash it as before.
                None => cache.sha256(&path, &no_cancellation).map_err(cannot_hash)?,
            };
            if verification == SourceVerification::Reused {
                note_verified_without_reading(progress, &path, metadata.len());
            }
            files.push(PortableArtifactFile {
                relative_path: PathBuf::from(relative),
                size_bytes: metadata.len(),
                sha256,
            });
        }
        Ok(Some(files))
    })
}

/// A non-HF imported, external, or trained entry is bound from its actual loader locators. A
/// provenance-only `source.path` is deliberately omitted: the loader never opens that field.
pub(crate) fn capture_local_model_entry(
    state: &AppState,
    entry: &Value,
    slot: &str,
) -> Result<Vec<PortableArtifactMember>, ApiError> {
    let mut locators = Vec::<(String, PathBuf)>::new();
    let mut allowed_roots = allowed_local_roots(state);
    for key in ["modelPath", "installedPath"] {
        if let Some(path) = entry.get(key).and_then(Value::as_str) {
            locators.push((key.to_owned(), PathBuf::from(path)));
        }
    }
    if let Some(paths) = entry.get("paths").and_then(Value::as_object) {
        for (key, path) in paths {
            if let Some(path) = path.as_str() {
                locators.push((format!("paths/{key}"), PathBuf::from(path)));
            }
        }
    }
    if let Some(components) = entry.get("components").and_then(Value::as_array) {
        for (index, component) in components.iter().enumerate() {
            if let Some(path) = component.get("path").and_then(Value::as_str) {
                locators.push((format!("components/{index}"), PathBuf::from(path)));
            }
        }
    }
    if let Some(checkpoint_id) = entry
        .pointer("/importPlan/checkpointId")
        .and_then(Value::as_str)
    {
        // The plan store verifies its trusted record, root grants, every source fingerprint and
        // layer content before exposing these paths. A linked checkpoint may live under a root
        // that is not the app data dir or a general external-model root.
        let resolved = sceneworks_core::checkpoint_plan_store::CheckpointPlanStore::open(
            &state.settings.data_dir,
        )
        .resolve(checkpoint_id)
        .map_err(|error| incomplete(format!("imported checkpoint plan is unavailable: {error}")))?;
        if resolved.layers.is_empty() {
            return Err(incomplete("imported checkpoint plan has no source layers"));
        }
        for layer in resolved.layers {
            if let Some(parent) = layer.path.parent() {
                allowed_roots.push(parent.to_path_buf());
            }
            locators.push((
                format!("importPlan/layers/{}", layer.layer.layer_id),
                layer.path,
            ));
        }
    }
    if locators.is_empty() {
        return Err(incomplete(format!(
            "{slot} has no pinned download or loadable local source"
        )));
    }
    // The loader prefers an explicit modelPath, then installedPath, then paths.model. Keep all
    // other declared component locators in the closure so an overlay cannot clear one of them.
    locators.sort_by_key(|(key, _)| {
        if key == "modelPath" {
            0
        } else if key == "installedPath" {
            1
        } else if key == "paths/model" {
            2
        } else {
            3
        }
    });
    if entry.pointer("/importPlan/checkpointId").is_none() {
        let model_id = entry
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| incomplete("local model entry has no registered id"))?;
        let builtin = crate::models::embedded_builtin_catalog_entry(|builtin| {
            builtin.get("id").and_then(Value::as_str) == Some(model_id)
        })?
        .is_some();
        let declared_training_provenance = entry
            .pointer("/provenance/trainingJobId")
            .and_then(Value::as_str)
            .is_some();
        if builtin || declared_training_provenance {
            // A publisher builtin or a claimed trained product must prove its producer. A
            // separately registered user model is authenticated by its server-owned catalog
            // record plus the exact Digest bytes frozen below and worker availability claims.
            verify_produced_local_source(state, entry, &locators[0].1)?;
        }
    }
    let cache = verified_source_cache(state);
    let mut members = Vec::new();
    for (index, (key, path)) in locators.into_iter().enumerate() {
        let mut files = capture_local_source_files(&cache, &path, &allowed_roots)?;
        if key.starts_with("importPlan/layers/") {
            if files.len() != 1 {
                return Err(incomplete("checkpoint plan layer is not one exact file"));
            }
            // The worker can own identical bytes under another filename. The private plan's
            // targetPath supplies the loader layout; this logical claim names only the bytes.
            files[0].relative_path = PathBuf::from("artifact");
        }
        let digest =
            portable_closure_sha256(&files).map_err(|error| incomplete(error.to_string()))?;
        let member = PortableArtifactMember {
            role: if index == 0 {
                ArtifactMemberRole::Primary
            } else {
                ArtifactMemberRole::RequiredComponent
            },
            component_id: (index != 0).then(|| format!("{slot}/{key}")),
            source: PortableSourceIdentity::Digest { sha256: digest },
            tier: None,
            files,
        };
        member
            .validate()
            .map_err(|error| incomplete(error.to_string()))?;
        members.push(member);
    }
    Ok(members)
}

async fn capture_local_model_entry_offloaded(
    state: &AppState,
    entry: &Value,
    slot: &str,
) -> Result<Vec<PortableArtifactMember>, ApiError> {
    let state = state.clone();
    let entry = entry.clone();
    let slot = slot.to_owned();
    blocking_source_capture(move || capture_local_model_entry(&state, &entry, &slot)).await
}

/// Conversion and trained full-base roots become portable only after the producer has written a
/// strong receipt and the API can tie its IDs and output path to a completed source job.
fn verify_produced_local_source(
    state: &AppState,
    entry: &Value,
    source: &Path,
) -> Result<(), ApiError> {
    let model_id = entry
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| incomplete("local model entry has no id"))?;
    let output_model_id = if entry.get("family").and_then(Value::as_str)
        == Some(sceneworks_core::training::iris::IRIS_FAMILY)
        && entry
            .pointer("/trainedCheckpoint/task")
            .and_then(Value::as_str)
            == Some("generation")
        && entry
            .pointer("/trainedCheckpoint/engineModel")
            .and_then(Value::as_str)
            == Some(model_id)
    {
        entry
            .pointer("/trainedCheckpoint/modelId")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .unwrap_or(model_id)
    } else {
        model_id
    };
    let root = if source.is_file() {
        source
            .parent()
            .ok_or_else(|| incomplete("local model file has no root"))?
    } else {
        source
    };
    let root = confine_artifact_path(root, &allowed_local_roots(state))
        .map_err(|error| incomplete(error.to_string()))?;
    let marker = root.join(".sceneworks-produced-artifact.json");
    let receipt: sceneworks_core::produced_artifacts::ProducedArtifactReceipt =
        serde_json::from_slice(&std::fs::read(marker).map_err(|error| {
            incomplete(format!(
                "local model producer receipt is unavailable: {error}"
            ))
        })?)
        .map_err(|error| incomplete(format!("local model producer receipt is invalid: {error}")))?;
    if receipt.output_model_id != output_model_id {
        return Err(incomplete(
            "local model producer output id differs from catalog",
        ));
    }
    let producer = state
        .jobs_store
        .get_job(&receipt.producer_job_id)
        .map_err(|error| incomplete(format!("local model producer job is unavailable: {error}")))?;
    if producer.status != JobStatus::Completed || producer.completed_at.is_none() {
        return Err(incomplete("local model producer job is not complete"));
    }
    match producer.job_type {
        JobType::ModelConvert => {
            let expected = state
                .settings
                .data_dir
                .join("models")
                .join("mlx")
                .join(output_model_id);
            let expected = confine_artifact_path(&expected, &allowed_local_roots(state))
                .map_err(|error| incomplete(error.to_string()))?;
            if root != expected
                || producer.payload.get("modelId").and_then(Value::as_str) != Some(output_model_id)
                || producer.payload.get("sourceRepo").and_then(Value::as_str)
                    != Some(receipt.source_artifact_id.as_str())
            {
                return Err(incomplete(
                    "converted model receipt differs from completed source job",
                ));
            }
        }
        JobType::LoraTrain => {
            let plan: sceneworks_core::training::TrainingPlan = serde_json::from_value(
                producer
                    .payload
                    .get("plan")
                    .cloned()
                    .ok_or_else(|| incomplete("trained model producer has no plan"))?,
            )
            .map_err(|error| incomplete(format!("trained model plan is invalid: {error}")))?;
            let (output, _) =
                crate::training::resolve_finetune_output_location(state, output_model_id);
            let output = if entry.get("family").and_then(Value::as_str)
                == Some(sceneworks_core::training::iris::IRIS_FAMILY)
            {
                crate::iris_training::iris_full_export_dir(&output, &plan.output.file_name)
                    .ok_or_else(|| incomplete("Iris producer has no valid export path"))?
            } else {
                output
            };
            let output = confine_artifact_path(&output, &allowed_local_roots(state))
                .map_err(|error| incomplete(error.to_string()))?;
            if root != output
                || producer
                    .payload
                    .get("manifestEntry")
                    .and_then(|manifest| manifest.get("id"))
                    .and_then(Value::as_str)
                    != Some(output_model_id)
                || plan.target.base_model != receipt.source_artifact_id
                || entry
                    .pointer("/provenance/trainingJobId")
                    .and_then(Value::as_str)
                    != Some(producer.id.as_str())
            {
                return Err(incomplete(
                    "trained model receipt differs from completed source job",
                ));
            }
        }
        _ => {
            return Err(incomplete(
                "local model receipt names an unsupported producer job",
            ))
        }
    }
    // The whole-tree fingerprint is read at most once per host while every file keeps its stamp.
    sceneworks_core::produced_artifacts::verify_produced_artifact_receipt(
        &verified_source_cache(state),
        &root,
        &producer.id,
        &receipt.source_artifact_id,
        output_model_id,
    )
    .map_err(|error| incomplete(format!("local model producer bytes changed: {error}")))?;
    Ok(())
}

async fn verify_produced_local_source_offloaded(
    state: &AppState,
    entry: &Value,
    source: &Path,
) -> Result<(), ApiError> {
    let state = state.clone();
    let entry = entry.clone();
    let source = source.to_path_buf();
    blocking_source_capture(move || verify_produced_local_source(&state, &entry, &source)).await
}

fn allowed_local_roots(state: &AppState) -> Vec<PathBuf> {
    allowed_local_roots_for(
        &state.settings.data_dir,
        &state.settings.external_model_roots,
    )
}

fn allowed_local_roots_for(data_dir: &Path, external_model_roots: &[PathBuf]) -> Vec<PathBuf> {
    // The configured Hugging Face cache is a managed root in its own right: it
    // commonly lives outside `data_dir` (the default `~/.cache/huggingface/hub`),
    // and installed HF-backed LoRAs and non-default text encoders resolve their
    // installed paths into it. The worker's `allowed_model_roots` already
    // authorizes it; capture must agree or those installed sources are refused
    // as "outside every managed root" (SW-7030, review 4533400131).
    std::iter::once(data_dir.to_path_buf())
        .chain(std::iter::once(
            sceneworks_core::hf_home::model_source_library(data_dir)
                .root()
                .to_path_buf(),
        ))
        .chain(external_model_roots.iter().cloned())
        .collect()
}

fn capture_local_source_files(
    cache: &VerifiedSourceCache,
    source: &Path,
    allowed_roots: &[PathBuf],
) -> Result<Vec<PortableArtifactFile>, ApiError> {
    let canonical = confine_artifact_path(source, allowed_roots)
        .map_err(|error| incomplete(error.to_string()))?;
    let logical_source = preserve_confined_file_name(source, &canonical, allowed_roots);
    let mut listed = Vec::new();
    collect_source_files(
        &logical_source,
        &logical_source,
        allowed_roots,
        &mut listed,
        0,
    )?;
    if listed.is_empty() {
        return Err(incomplete(
            "selected local model source has no regular files",
        ));
    }
    // List every file before hashing any, so verification progress counts the whole source.
    let sized = listed
        .iter()
        .map(|file| {
            (
                file.canonical.clone(),
                file.size_bytes,
                file.relative_path.clone(),
            )
        })
        .collect::<Vec<_>>();
    let mut selected = with_verification_progress(&sized, |progress| {
        listed
            .into_iter()
            .map(|file| {
                // Hashed once per host while the file's stamp is unchanged (shared with the
                // worker's check).
                let (sha256, verification) = cache
                    .sha256(&file.canonical, &no_cancellation)
                    .map_err(|error| {
                        incomplete(format!("local model file cannot be hashed: {error}"))
                    })?;
                if verification == SourceVerification::Reused {
                    note_verified_without_reading(progress, &file.canonical, file.size_bytes);
                }
                Ok(PortableArtifactFile {
                    relative_path: file.relative_path,
                    size_bytes: file.size_bytes,
                    sha256,
                })
            })
            .collect::<Result<Vec<_>, ApiError>>()
    })?;
    selected.sort();
    Ok(selected)
}

/// A regular file of a local model source, listed before it is hashed.
struct ListedSourceFile {
    relative_path: PathBuf,
    canonical: PathBuf,
    size_bytes: u64,
}

/// Preserve the loader-visible filename when `source` is an extension-bearing symlink inside a
/// confined root whose canonical target is an extensionless content-addressed blob (the standard
/// Hugging Face hub `snapshots/<rev>/<name>.<ext> -> ../../blobs/<oid>` layout on Unix). Worker
/// inventory and rebinding (`builtin_lora_source_paths`, `loadable_confined_lora_path`, and
/// `selected_text_encoder_root_and_files`) retain that snapshot filename, and mlx-rs requires the
/// `.safetensors` extension at load time.
fn preserve_confined_file_name(
    source: &Path,
    canonical: &Path,
    allowed_roots: &[PathBuf],
) -> PathBuf {
    if !canonical.is_file() || canonical.extension().is_some() || source.extension().is_none() {
        return canonical.to_path_buf();
    }
    let (Some(parent), Some(file_name)) = (source.parent(), source.file_name()) else {
        return canonical.to_path_buf();
    };
    if sceneworks_core::model_artifacts::ArtifactFile::new(file_name).is_err() {
        return canonical.to_path_buf();
    }
    let Ok(confined_parent) = confine_artifact_path(parent, allowed_roots) else {
        return canonical.to_path_buf();
    };
    let candidate = confined_parent.join(file_name);
    match std::fs::canonicalize(&candidate) {
        Ok(resolved) if resolved == canonical => candidate,
        _ => canonical.to_path_buf(),
    }
}

async fn capture_local_source_files_offloaded(
    state: &AppState,
    source: &Path,
    allowed_roots: &[PathBuf],
) -> Result<Vec<PortableArtifactFile>, ApiError> {
    let cache = verified_source_cache(state);
    let source = source.to_path_buf();
    let allowed_roots = allowed_roots.to_vec();
    blocking_source_capture(move || capture_local_source_files(&cache, &source, &allowed_roots))
        .await
}

fn collect_source_files(
    root: &Path,
    path: &Path,
    allowed_roots: &[PathBuf],
    selected: &mut Vec<ListedSourceFile>,
    depth: usize,
) -> Result<(), ApiError> {
    if depth > 32 || selected.len() >= 10_000 {
        return Err(incomplete(
            "local model source exceeds portable closure bounds",
        ));
    }
    // Confinement, directory reads and hashing resolve through the CANONICAL target; the
    // loader-visible relative name follows the link itself. Replacing `path` with its canonical
    // symlink target (the previous behavior) rebased each linked child onto the target's root,
    // so `strip_prefix(root)` rejected a valid linked file — a converted install's borrowed
    // text-encoder/VAE absolute symlinks — as "escaping its selected source". The two concerns
    // stay separate: a link must still confine to a managed root (a target outside every allowed
    // root is refused below), but its in-source name is what the loader opens, including inside
    // linked directories.
    let canonical = confine_artifact_path(path, allowed_roots)
        .map_err(|error| incomplete(error.to_string()))?;
    let metadata = std::fs::metadata(&canonical)
        .map_err(|error| incomplete(format!("local model source is unavailable: {error}")))?;
    if metadata.is_dir() {
        let mut children = std::fs::read_dir(&canonical)
            .map_err(|error| incomplete(format!("local model directory is unreadable: {error}")))?
            .map(|entry| entry.map(|entry| entry.file_name()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| incomplete(format!("local model directory is unreadable: {error}")))?;
        children.sort();
        for child in children {
            collect_source_files(root, &path.join(child), allowed_roots, selected, depth + 1)?;
        }
        return Ok(());
    }
    if !metadata.is_file() {
        return Err(incomplete(
            "selected local model source is not a regular file",
        ));
    }
    let relative_path = if root == path {
        PathBuf::from(
            path.file_name()
                .ok_or_else(|| incomplete("local model file has no name"))?,
        )
    } else {
        path.strip_prefix(root)
            .map_err(|_| incomplete("local model file escapes its selected source"))?
            .to_path_buf()
    };
    if matches!(
        relative_path.to_str(),
        Some(
            ".sceneworks-artifact-provenance.json"
                | ".sceneworks-artifact-provenance.lock"
                | ".sceneworks-produced-artifact.json"
                | ".sceneworks-produced-artifact.lock"
        )
    ) {
        // Producer receipts attest the loader-visible content and exclude their own mutable
        // markers. Keep the portable byte ledger identical to that content scope.
        return Ok(());
    }
    selected.push(ListedSourceFile {
        relative_path,
        canonical,
        size_bytes: metadata.len(),
    });
    Ok(())
}

fn capture_selected_request_overlays(
    state: &AppState,
    payload: &JsonObject,
) -> Result<Vec<PortableArtifactMember>, ApiError> {
    let mut members = Vec::new();
    let value = Value::Object(payload.clone());
    let allowed_roots = allowed_local_roots(state);
    let cache = verified_source_cache(state);
    for (slot, record) in enumerate_portable_array_slots(&value, &["loras", "lokrs", "controls"]) {
        if slot.starts_with("lokrs/") || slot.contains("/lokrs/") {
            return Err(incomplete(format!(
                "selected LoKr source {slot} has no registered native loader contract"
            )));
        }
        let role = if slot.contains("/controls/") || slot.starts_with("controls/") {
            ArtifactMemberRole::Control
        } else {
            ArtifactMemberRole::Lora
        };
        let locator = if role == ArtifactMemberRole::Lora {
            sceneworks_core::lora_family::adapter_record_path(record)
        } else {
            record
                .get("modelPath")
                .or_else(|| record.get("installedPath"))
                .or_else(|| record.get("path"))
                .and_then(Value::as_str)
                .map(PathBuf::from)
        };
        let Some(locator) = locator else {
            if role == ArtifactMemberRole::Control {
                // A control record without model source is conditioning input, not a weight.
                continue;
            }
            if record.get("index").is_some()
                && record.get("id").is_none()
                && record.get("path").is_none()
                && record.get("installedPath").is_none()
                && record.get("sourcePath").is_none()
            {
                // A phase can refer to an already selected top-level adapter by index. It opens
                // no additional source and remains bound by the authored options digest.
                continue;
            }
            return Err(incomplete(format!(
                "selected adapter {slot} has no loadable source"
            )));
        };
        let files = capture_local_source_files(&cache, &locator, &allowed_roots)?;
        let digest =
            portable_closure_sha256(&files).map_err(|error| incomplete(error.to_string()))?;
        let member = PortableArtifactMember {
            role,
            component_id: Some(slot),
            source: PortableSourceIdentity::Digest { sha256: digest },
            tier: None,
            files,
        };
        member
            .validate()
            .map_err(|error| incomplete(error.to_string()))?;
        members.push(member);
    }
    Ok(members)
}

async fn capture_selected_request_overlays_offloaded(
    state: &AppState,
    payload: &JsonObject,
) -> Result<Vec<PortableArtifactMember>, ApiError> {
    let state = state.clone();
    let payload = payload.clone();
    blocking_source_capture(move || capture_selected_request_overlays(&state, &payload)).await
}

#[cfg(test)]
mod tests {
    #[test]
    fn ideogram_training_excludes_only_publisher_documentation() {
        use super::is_ideogram_snapshot_documentation;
        use std::path::Path;

        for name in [
            ".gitattributes",
            "README.md",
            "assets/benchmark/rapidata_multistep_edit.svg",
            "assets/demo/album_cover.webp",
        ] {
            assert!(
                is_ideogram_snapshot_documentation(Path::new(name)),
                "{name}"
            );
        }
        assert!(is_ideogram_snapshot_documentation(
            &Path::new("magic_prompt_lora").join("README.md")
        ));
        for name in [
            "model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL",
            "magic_prompt_lora/adapter_config.json",
            "transformer/model.safetensors",
            "text_encoder/README.md",
            "assets/model.safetensors",
        ] {
            assert!(
                !is_ideogram_snapshot_documentation(Path::new(name)),
                "{name}"
            );
        }
    }

    #[tokio::test]
    async fn image_detector_requires_both_exact_local_files_offline() {
        use sceneworks_core::image_ai_analysis as analysis;
        let dir = tempfile::tempdir().unwrap();
        let mut settings = crate::tests::support::test_settings(&dir);
        settings.run_utility_inprocess = true;
        let _hub = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
            settings.data_dir.clone(),
            dir.path().join("hub"),
        );
        let (_, state) = crate::create_app_with_state(settings).unwrap();
        *state.test_hooks.pinned_metadata_remote.lock() = Some(std::sync::Arc::new(|_, _, _| {
            panic!("detector must not request remote metadata")
        }));
        let entry =
            sceneworks_core::builtin_manifests::builtin_model_entry(analysis::MODEL_ID).unwrap();
        for (row, role) in entry["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .zip([ArtifactMemberRole::Primary, ArtifactMemberRole::CoRequisite])
        {
            let err = capture_download_member(&state, row, role, None)
                .await
                .unwrap_err();
            assert!(
                err.detail.contains(analysis::INSTALL_MESSAGE),
                "{}",
                err.detail
            );
        }
        let mut payload = JsonObject::new();
        crate::model_sources::ensure_runtime_model_sources(
            &state,
            &JobType::ImageAiAnalysis,
            &mut payload,
        )
        .await
        .unwrap();
        assert_eq!(
            payload["modelManifestEntry"]["downloads"],
            entry["downloads"]
        );
        let err = capture_portable_model_binding_inner(
            &state,
            &JobType::ImageAiAnalysis,
            &payload,
            "cpu",
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(
            err.detail.contains(analysis::INSTALL_MESSAGE),
            "{}",
            err.detail
        );
    }

    #[tokio::test]
    async fn image_detector_submission_refuses_disabled_api_local_worker_before_binding() {
        let dir = tempfile::tempdir().unwrap();
        let (_, state) =
            crate::create_app_with_state(crate::tests::support::test_settings(&dir)).unwrap();
        let err = capture_portable_model_binding_inner(
            &state,
            &JobType::ImageAiAnalysis,
            &JsonObject::new(),
            "cpu",
            None,
            None,
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, Some("image_analysis_local_worker_unavailable"));
        assert!(!sceneworks_core::worker_scope::api_utility_supports_image_analysis("mlx", None));
        assert!(
            !sceneworks_core::worker_scope::api_utility_supports_image_analysis(
                "cpu",
                Some("model_download")
            )
        );
        assert!(sceneworks_core::worker_scope::api_utility_supports_image_analysis("cpu", None));
    }

    use super::*;

    /// A verdict store outside the captured trees, so its records never join a closure.
    fn scratch_cache() -> (tempfile::TempDir, VerifiedSourceCache) {
        let dir = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::new(dir.path().join("verified"));
        (dir, cache)
    }
    use sceneworks_core::model_artifacts::portable_binding::model_free_job;
    use serde_json::json;

    fn expected_image_provider(
        job_type: &JobType,
        payload: &JsonObject,
        entries: &[(String, &Value)],
        backend: &str,
        sources: &[SelectedRouteSource],
    ) -> Option<PortableExpectedProvider> {
        super::expected_image_provider(
            job_type,
            payload,
            &RouteOptionFacts::from_payload_syntax(payload),
            entries,
            backend,
            sources,
        )
    }

    #[test]
    fn server_route_provider_pairs_ignore_authored_provider_strings() {
        for (model_id, backend, expected) in [
            ("pulid_flux_dev", "candle", "pulid_flux"),
            ("instantid_realvisxl", "candle", "instantid"),
            ("realvisxl", "candle", "sdxl"),
            ("realvisxl_lightning", "candle", "sdxl"),
            ("illustrious_xl_v1", "mlx", "sdxl"),
            ("illustrious_xl_v2", "candle", "sdxl"),
        ] {
            let entry = json!({"id":model_id,"providerId":"client_spoof"});
            let entries = vec![("modelManifestEntry".to_owned(), &entry)];
            let payload =
                json!({"model":model_id,"mode":"text_to_image","providerId":"client_spoof"})
                    .as_object()
                    .unwrap()
                    .clone();
            let bound =
                expected_image_provider(&JobType::ImageGenerate, &payload, &entries, backend, &[])
                    .unwrap();
            assert_eq!(bound.provider_id, expected, "{model_id}/{backend}");
            assert_eq!(bound.model_id, model_id);
            assert_eq!(bound.model_slot, "modelManifestEntry");
        }
    }

    #[test]
    fn strict_control_provider_is_selected_from_finite_server_source_map() {
        for (model_id, backend, expected) in [
            ("flux_dev", "candle", "flux1_dev_control"),
            ("flux2_dev", "mlx", "flux2_dev_control"),
            ("z_image_turbo", "candle", "z_image_turbo_control"),
            ("z_image", "candle", "z_image_control"),
            ("qwen_image", "mlx", "qwen_image_control"),
            ("kolors", "candle", "kolors_control"),
            ("krea_2_turbo", "candle", "krea_2_turbo_control"),
            ("realvisxl", "candle", "sdxl"),
        ] {
            let entry = json!({"id":model_id,"baseModel":"z_image","providerId":"client_spoof"});
            let entries = vec![("modelManifestEntry".to_owned(), &entry)];
            let payload = json!({"model":model_id,"advanced":{"poses":[{"pose":"x"}]}})
                .as_object()
                .unwrap()
                .clone();
            let sources = vec![SelectedRouteSource {
                model_slot: "modelManifestEntry".into(),
                component_id: "strict_control".into(),
                role: ArtifactMemberRole::Control,
                source: SelectedSourceLocation::ManifestDownload(json!({})),
                selected_tier: None,
            }];
            assert_eq!(
                expected_image_provider(
                    &JobType::ImageGenerate,
                    &payload,
                    &entries,
                    backend,
                    &sources,
                )
                .unwrap()
                .provider_id,
                expected,
                "{model_id}/{backend}"
            );
            assert!(expected_image_provider(
                &JobType::ImageEdit,
                &payload,
                &entries,
                backend,
                &sources,
            )
            .is_none());
        }
    }

    #[test]
    fn expected_provider_uses_resolved_pose_facts() {
        let entry = json!({"id":"realvisxl"});
        let entries = vec![("modelManifestEntry".to_owned(), &entry)];
        let plain = json!({"model":"realvisxl","mode":"text_to_image"});
        let posed = json!({"model":"realvisxl","mode":"text_to_image","advanced":{"poses":[{}]}});
        for (payload, resolved, expected) in [(&plain, &posed, false), (&posed, &plain, true)] {
            let facts = RouteOptionFacts::from_payload_syntax(resolved.as_object().unwrap());
            assert_eq!(
                super::expected_image_provider(
                    &JobType::ImageGenerate,
                    payload.as_object().unwrap(),
                    &facts,
                    &entries,
                    "candle",
                    &[],
                )
                .is_some(),
                expected,
            );
        }
    }

    #[test]
    fn unknown_and_conditioned_routes_do_not_infer_a_primary_provider() {
        let entry = json!({"id":"realvisxl","providerId":"client_spoof"});
        let entries = vec![("modelManifestEntry".to_owned(), &entry)];
        for payload in [
            json!({"model":"realvisxl","mode":"character_image","providerId":"sdxl"}),
            json!({"model":"realvisxl","mode":"text_to_image","referenceAssetId":"ref"}),
            json!({"model":"realvisxl","mode":"text_to_image","referenceAssetIds":["ref"]}),
            json!({"model":"realvisxl","mode":"text_to_image","advanced":{"poses":[{}]}}),
        ] {
            assert!(expected_image_provider(
                &JobType::ImageGenerate,
                payload.as_object().unwrap(),
                &entries,
                "candle",
                &[],
            )
            .is_none());
        }
        let plain = json!({"model":"realvisxl","mode":"text_to_image"});
        assert!(expected_image_provider(
            &JobType::ImageEdit,
            plain.as_object().unwrap(),
            &entries,
            "candle",
            &[],
        )
        .is_none());
        let bespoke = json!({"id":"pulid_flux_dev","providerId":"client_spoof"});
        let bespoke_entries = vec![("modelManifestEntry".to_owned(), &bespoke)];
        assert!(expected_image_provider(
            &JobType::ImageGenerate,
            plain.as_object().unwrap(),
            &bespoke_entries,
            "unregistered",
            &[],
        )
        .is_none());
    }

    /// SW-7031 AC4 / Codex 4541859826: presentation is not source identity. A rename, UI copy,
    /// defaults, limits, capabilities, tags, visibility, license display text or memory evidence
    /// change must still bind an unchanged historical source; the authored text encoder stays
    /// compared by its selection, not its host path.
    #[tokio::test]
    async fn historical_identity_ignores_presentation_but_not_source() {
        let root = tempfile::tempdir().unwrap();
        let (_, state) = crate::create_app_with_state(crate::tests::support::test_settings(&root))
            .expect("test API state");
        let old = json!({"modelManifestEntry":{
            "id":"example", "family":"flux", "type":"image", "catalogScope":"builtin",
            "name":"Example", "ui":{"label":"Example","description":"old copy"},
            "defaults":{"steps":20,"resolution":"1024x1024"}, "limits":{"count":[1,2]},
            "capabilities":["text_to_image"], "tags":["old"], "hidden":false,
            "licenseNotice":"old notice",
            "mlx":{"minMemoryGb":24},
            "downloads":[{"provider":"huggingface","repo":"owner/model","revision":"a".repeat(40),
                "files":["model.safetensors"],"estimatedSizeBytes":10,"footprint":{"peakMemoryBytes":1}}],
            "resolvedTextEncoder":{"selectionId":"encoder-a","sourceKind":"directory","path":"/root-a/te"}
        }})
        .as_object()
        .unwrap()
        .clone();
        let mut presentation = old.clone();
        {
            let entry = presentation.get_mut("modelManifestEntry").unwrap();
            entry["name"] = json!("Renamed example");
            entry["ui"] = json!({"label":"Renamed","description":"new copy"});
            entry["defaults"] = json!({"steps":8,"resolution":"768x768"});
            entry["limits"] = json!({"count":[1]});
            entry["capabilities"] = json!(["text_to_image", "image_to_image"]);
            entry["tags"] = json!(["new"]);
            entry["hidden"] = json!(true);
            entry["licenseNotice"] = json!("new notice");
            entry["mlx"] = json!({"minMemoryGb":32});
            entry["downloads"][0]["estimatedSizeBytes"] = json!(11);
            entry["downloads"][0]["footprint"] = json!({"peakMemoryBytes":2});
            entry["resolvedTextEncoder"]["path"] = json!("/root-b/te");
        }
        assert_eq!(
            historical_source_identity(&old["modelManifestEntry"]),
            historical_source_identity(&presentation["modelManifestEntry"])
        );
        validate_historical_source_carrier(&state, &old, &presentation)
            .await
            .expect("presentation-only edits keep the historical source");

        for (pointer, replacement) in [
            ("/downloads/0/revision", json!("b".repeat(40))),
            ("/downloads/0/files", json!(["other.safetensors"])),
            ("/resolvedTextEncoder/selectionId", json!("encoder-b")),
            ("/family", json!("other_family")),
            ("/baseModel", json!("replacement-base")),
        ] {
            let mut changed = old.clone();
            let entry = changed.get_mut("modelManifestEntry").unwrap();
            if let Some(slot) = entry.pointer_mut(pointer) {
                *slot = replacement;
            } else {
                entry[pointer.trim_start_matches('/')] = replacement;
            }
            assert!(
                validate_historical_source_carrier(&state, &old, &changed)
                    .await
                    .is_err(),
                "{pointer} is source identity"
            );
        }
        let mut dropped_encoder = old.clone();
        dropped_encoder
            .get_mut("modelManifestEntry")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove("resolvedTextEncoder");
        assert!(
            validate_historical_source_carrier(&state, &old, &dropped_encoder)
                .await
                .is_err(),
            "an authored encoder must not be silently dropped"
        );
    }

    /// A builtin carrier stamped by the pre-registry code (memory evidence inline on the entry,
    /// older presentation) must bind against today's registry projection of the same pinned
    /// source. Its `paths` are install locators of that pinned download, not a local authority.
    #[tokio::test]
    async fn stamped_builtin_carrier_binds_against_the_current_registry_projection() {
        let root = tempfile::tempdir().unwrap();
        let (_, state) = crate::create_app_with_state(crate::tests::support::test_settings(&root))
            .expect("test API state");
        let mut current = json!({"projectId":"project-1","model":"z_image_turbo","mode":"text_to_image","prompt":"p"})
            .as_object()
            .unwrap()
            .clone();
        crate::jobs::canonicalize_image_model_payload(
            &state,
            &JobType::ImageGenerate,
            &mut current,
        )
        .await
        .expect("builtin canonicalizes");
        assert!(
            current["modelManifestEntry"].get("paths").is_some(),
            "the shipped builtin carries install locators: {}",
            current["modelManifestEntry"]
        );
        validate_historical_source_carrier(&state, &current, &current)
            .await
            .expect("today's stamped builtin binds");
        let mut pre_registry = current.clone();
        {
            let entry = pre_registry.get_mut("modelManifestEntry").unwrap();
            entry["name"] = json!("Z-Image Turbo (old name)");
            entry["defaults"]["steps"] = json!(4);
            entry["mlx"]["minMemoryGb"] = json!(40);
            entry["mlx"]["calibrations"] = json!([{"abi":3}]);
            entry["candle"]["supportsSequentialOffload"] = json!(true);
            entry["downloads"][0]["footprint"]["residentMemoryBytes"] = json!(5776463496_u64);
        }
        validate_historical_source_carrier(&state, &pre_registry, &current)
            .await
            .expect("a pre-registry stamp of the same pinned builtin binds");
        let mut replaced = pre_registry.clone();
        replaced.get_mut("modelManifestEntry").unwrap()["downloads"][0]["revision"] =
            json!("c".repeat(40));
        assert!(
            validate_historical_source_carrier(&state, &replaced, &current)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn historical_carrier_allows_root_move_but_not_catalog_replacement() {
        let root = tempfile::tempdir().unwrap();
        let (_, state) = crate::create_app_with_state(crate::tests::support::test_settings(&root))
            .expect("test API state");
        let old = json!({"modelManifestEntry":{
            "id":"example", "family":"flux", "type":"image",
            "download":{"repo":"owner/model", "revision":"a".repeat(40)},
            "files":["model.safetensors"]
        }})
        .as_object()
        .unwrap()
        .clone();
        validate_historical_source_carrier(&state, &old, &old)
            .await
            .unwrap();
        let mut replaced = old.clone();
        replaced.get_mut("modelManifestEntry").unwrap()["download"]["revision"] =
            json!("b".repeat(40));
        assert!(validate_historical_source_carrier(&state, &old, &replaced)
            .await
            .is_err());
        let mut swapped_file = old.clone();
        swapped_file.get_mut("modelManifestEntry").unwrap()["download"]["path"] =
            json!("other-weights.safetensors");
        assert!(
            validate_historical_source_carrier(&state, &old, &swapped_file)
                .await
                .is_err()
        );
        let mut path_only = old.clone();
        path_only.get_mut("modelManifestEntry").unwrap()["download"] = Value::Null;
        path_only.get_mut("modelManifestEntry").unwrap()["paths"] =
            json!({"model":"/root-a/model.safetensors"});
        let mut moved = path_only.clone();
        moved.get_mut("modelManifestEntry").unwrap()["paths"] =
            json!({"model":"/root-b/model.safetensors"});
        assert_eq!(
            historical_source_identity(&path_only["modelManifestEntry"]),
            historical_source_identity(&moved["modelManifestEntry"])
        );
        assert!(
            validate_historical_source_carrier(&state, &path_only, &moved)
                .await
                .is_err()
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn installed_hash_does_not_block_unrelated_request_task() {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join("model.safetensors");
        std::fs::write(&file, b"weights").unwrap();
        let expected = sceneworks_core::hashing::sha256_file(&file).unwrap();
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (progress_tx, progress_rx) = std::sync::mpsc::channel();
        // The watchdog releases the hash even if someone accidentally moves it back onto the
        // current-thread scheduler. That regression then fails without hanging the test suite.
        let release = std::thread::spawn(move || {
            let progressed = progress_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .is_ok();
            let _ = release_tx.send(());
            progressed
        });
        let hash = tokio::spawn(async move {
            blocking_source_capture(move || {
                let _ = entered_tx.send(());
                release_rx.recv().unwrap();
                sceneworks_core::hashing::sha256_file(&file)
                    .map_err(|error| ApiError::internal(error.to_string()))
            })
            .await
        });
        entered_rx.await.unwrap();
        tokio::spawn(async move { progress_tx.send(()).unwrap() })
            .await
            .unwrap();
        assert_eq!(hash.await.unwrap().unwrap(), expected);
        assert!(
            release.join().unwrap(),
            "a blocking content hash stalled the Tokio request task"
        );
    }

    #[test]
    fn cached_krea_tier_authenticates_only_the_imported_companions() {
        let dir = tempfile::tempdir().unwrap();
        let file = |relative: &str| PortableArtifactFile {
            relative_path: relative.into(),
            size_bytes: 1,
            sha256: format!("sha256:{}", "a".repeat(64)),
        };
        let config = file("bf16/transformer/config.json");
        let encoder = file("bf16/text_encoder/model.safetensors");
        let mut full = TrustedPinnedLedger {
            schema_version: TRUSTED_PINNED_LEDGER_VERSION,
            base_url: "https://huggingface.co".into(),
            repo: "SceneWorks/krea-2-turbo-mlx".into(),
            revision: "b".repeat(40),
            selectors: vec!["bf16/transformer/*".into(), "bf16/text_encoder/*".into()],
            files: vec![
                config.clone(),
                encoder.clone(),
                file("bf16/transformer/unused.safetensors"),
            ],
        };
        full.files.sort();
        let key =
            trusted_pinned_ledger_key(&full.base_url, &full.repo, &full.revision, &full.selectors);
        let path = trusted_pinned_ledger_path(dir.path(), &key);
        write_trusted_pinned_ledger(&path, &full).unwrap();
        let mut request = TrustedPinnedLedger {
            files: Vec::new(),
            ..full.clone()
        };
        request.selectors[0] = "bf16/transformer/config.json".into();
        let mut expected = vec![config, encoder];
        expected.sort();
        assert_eq!(
            read_trusted_krea_companions(dir.path(), &request),
            Some(expected)
        );
        request.revision = "c".repeat(40);
        assert_eq!(read_trusted_krea_companions(dir.path(), &request), None);

        request.revision.clone_from(&full.revision);
        let member = full
            .files
            .iter_mut()
            .find(|member| member.relative_path == Path::new("bf16/transformer/config.json"))
            .unwrap();
        member.relative_path = "bf16/transformer/CONFIG.JSON".into();
        full.files.sort();
        write_trusted_pinned_ledger(&path, &full).unwrap();
        assert_eq!(read_trusted_krea_companions(dir.path(), &request), None);
    }

    /// A fresh API process has an empty process cache. Model the restart for one repository
    /// without disturbing other tests' cache entries.
    fn forget_process_pinned_metadata(repo: &str) {
        let marker = format!("\0{repo}\0");
        if let Some(cache) = PINNED_METADATA_CACHE.get() {
            cache
                .lock()
                .unwrap()
                .retain(|key, _| !key.contains(&marker));
        }
    }

    /// Codex review of #3375 (finding A): an installed builtin admitted once online is admitted
    /// again after an API restart with Hugging Face unreachable. The trusted file ledger recorded
    /// from upstream is persisted; the installed bytes are still rehashed against it, so a
    /// substituted install is refused; and a revision this host never recorded is refused with a
    /// typed error, not admitted on the strength of a local receipt.
    #[tokio::test]
    async fn installed_pinned_source_is_admitted_offline_after_restart_from_the_trusted_ledger() {
        let _hf_cache = crate::tests::support::isolate_hf_cache();
        let root = tempfile::tempdir().unwrap();
        let settings = crate::tests::support::test_settings(&root);
        let (_, state) = crate::create_app_with_state(settings.clone()).expect("test API state");
        let repo = "owner/offline-ledger-fixture";
        let revision = "b".repeat(40);
        let relative = "model.safetensors";
        let snapshot =
            sceneworks_core::hf_home::huggingface_repo_cache_path(&state.settings.data_dir, repo)
                .unwrap()
                .join("snapshots")
                .join(&revision);
        std::fs::create_dir_all(&snapshot).unwrap();
        let path = snapshot.join(relative);
        std::fs::write(&path, b"trusted").unwrap();
        let receipt_dir = state
            .settings
            .data_dir
            .join("models")
            .join(safe_download_dir(repo));
        std::fs::create_dir_all(&receipt_dir).unwrap();
        std::fs::write(
            receipt_dir.join(".sceneworks-download-complete.json"),
            json!({"repo":repo,"snapshotRevision":revision,"variant":"default",
                "resolvedFiles":[relative]})
            .to_string(),
        )
        .unwrap();
        let trusted = PortableArtifactFile {
            relative_path: relative.into(),
            size_bytes: 7,
            sha256: format!(
                "sha256:{}",
                sceneworks_core::hashing::sha256_bytes(b"trusted")
            ),
        };
        let download = json!({"repo":repo,"revision":revision,"files":[relative]});

        // Online: upstream supplies the trusted ledger.
        let upstream = trusted.clone();
        *state.test_hooks.pinned_metadata_remote.lock() =
            Some(std::sync::Arc::new(move |_, _, _| {
                Ok(vec![upstream.clone()])
            }));
        let online = capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect("online admission records the trusted ledger");
        assert_eq!(online.files, vec![trusted.clone()]);
        drop(state);

        // Restart with the network unreachable: a new process state over the same data dir.
        forget_process_pinned_metadata(repo);
        let (_, state) = crate::create_app_with_state(settings).expect("restarted API state");
        let remote_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls = remote_calls.clone();
        *state.test_hooks.pinned_metadata_remote.lock() =
            Some(std::sync::Arc::new(move |_, _, _| {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err("network unreachable".to_owned())
            }));
        let offline = capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect("an installed source admitted before is admitted offline after a restart");
        assert_eq!(offline, online);
        assert_eq!(
            remote_calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "the persisted trusted ledger answers without a network request"
        );

        // The installed bytes are still verified against the ledger.
        std::fs::write(&path, b"changed").unwrap();
        let error = capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect_err("a substituted install is refused offline");
        assert!(error.detail.contains("files differ from the pinned source"));
        std::fs::write(&path, b"trusted").unwrap();

        // A revision with no recorded ledger is refused, typed and promptly, even when a local
        // receipt names it: a receipt carries no content hashes and is never the trust root.
        let unrecorded = "c".repeat(40);
        std::fs::write(
            receipt_dir.join(".sceneworks-download-complete.json"),
            json!({"repo":repo,"snapshotRevision":unrecorded,"variant":"default",
                "resolvedFiles":[relative]})
            .to_string(),
        )
        .unwrap();
        let error = capture_download_member(
            &state,
            &json!({"repo":repo,"revision":unrecorded,"files":[relative]}),
            ArtifactMemberRole::Primary,
            None,
        )
        .await
        .expect_err("no trusted ledger and no network refuses the source");
        assert_eq!(error.code, Some("model_artifact_incomplete"));
        assert!(
            error.detail.contains("network unreachable"),
            "{}",
            error.detail
        );
        assert_eq!(remote_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn receipted_pinned_file_is_rehashed_after_substitution() {
        let _hf_cache = crate::tests::support::isolate_hf_cache();
        let root = tempfile::tempdir().unwrap();
        let (_, state) = crate::create_app_with_state(crate::tests::support::test_settings(&root))
            .expect("test API state");
        let repo = "owner/receipt-fixture";
        let revision = "a".repeat(40);
        let relative = "model.safetensors";
        let snapshot =
            sceneworks_core::hf_home::huggingface_repo_cache_path(&state.settings.data_dir, repo)
                .unwrap()
                .join("snapshots")
                .join(&revision);
        std::fs::create_dir_all(&snapshot).unwrap();
        let path = snapshot.join(relative);
        std::fs::write(&path, b"trusted").unwrap();
        let receipt_dir = state
            .settings
            .data_dir
            .join("models")
            .join(safe_download_dir(repo));
        std::fs::create_dir_all(&receipt_dir).unwrap();
        std::fs::write(
            receipt_dir.join(".sceneworks-download-complete.json"),
            json!({"repo":repo,"snapshotRevision":revision,"variant":"default",
                "resolvedFiles":[relative]})
            .to_string(),
        )
        .unwrap();
        let trusted = PortableArtifactFile {
            relative_path: relative.into(),
            size_bytes: 7,
            sha256: format!(
                "sha256:{}",
                sceneworks_core::hashing::sha256_bytes(b"trusted")
            ),
        };
        *state.test_hooks.pinned_metadata_override.lock() =
            Some(std::sync::Arc::new(move |_, _, _| vec![trusted.clone()]));
        let download = json!({"repo":repo,"revision":revision,"files":[relative]});
        capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect("original installed bytes match the pinned source");
        std::fs::write(&path, b"changed").unwrap();
        let error = capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect_err("same-size substituted installed bytes are refused");
        assert!(error.detail.contains("files differ from the pinned source"));
    }

    /// Older than the verified-source stamp's racy window, so a recorded verdict may stand in
    /// for a hash.
    fn settle_mtime(path: &Path, modified: std::time::SystemTime) {
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(modified)
            .unwrap();
    }

    /// Every read of `path` (by its real path) this process made to hash it, from any thread or
    /// blocking task.
    fn reads(path: &Path) -> usize {
        sceneworks_core::verified_source_cache::read_counts::of(
            &std::fs::canonicalize(path).unwrap(),
        )
    }

    /// One receipted install of `owner/hash-once` whose pinned ledger names `bytes`.
    fn receipted_install(
        state: &AppState,
        bytes: &[u8],
    ) -> (PathBuf, Vec<PortableArtifactFile>, Value) {
        let repo = "owner/hash-once";
        let revision = "a".repeat(40);
        let relative = "model.safetensors";
        let snapshot =
            sceneworks_core::hf_home::huggingface_repo_cache_path(&state.settings.data_dir, repo)
                .unwrap()
                .join("snapshots")
                .join(&revision);
        std::fs::create_dir_all(&snapshot).unwrap();
        let path = snapshot.join(relative);
        std::fs::write(&path, bytes).unwrap();
        let receipt_dir = state
            .settings
            .data_dir
            .join("models")
            .join(safe_download_dir(repo));
        std::fs::create_dir_all(&receipt_dir).unwrap();
        std::fs::write(
            receipt_dir.join(".sceneworks-download-complete.json"),
            json!({"repo":repo,"snapshotRevision":revision,"variant":"default",
                "resolvedFiles":[relative]})
            .to_string(),
        )
        .unwrap();
        let pinned = vec![PortableArtifactFile {
            relative_path: relative.into(),
            size_bytes: bytes.len() as u64,
            sha256: format!("sha256:{}", sceneworks_core::hashing::sha256_bytes(bytes)),
        }];
        let download = json!({"repo":repo,"revision":revision,"files":[relative]});
        (path, pinned, download)
    }

    fn capture_receipted(
        state: &AppState,
        pinned: &[PortableArtifactFile],
    ) -> Result<Option<Vec<PortableArtifactFile>>, ApiError> {
        capture_receipted_local_files(
            state,
            "owner/hash-once",
            &"a".repeat(40),
            "default",
            &["model.safetensors".to_owned()],
            pinned,
        )
    }

    #[test]
    fn routes_that_fail_for_one_reason_report_it_once() {
        let missing = || {
            missing_installed_files(
                "owner/model",
                "abc",
                &["a", "b", "c", "d", "e"].map(str::to_owned),
            )
        };
        let shared = combined_route_failure(vec![
            ("mlx:macos".to_owned(), missing()),
            ("candle:windows".to_owned(), missing()),
        ]);
        assert_eq!(shared.detail, missing().detail);
        assert_eq!(shared.code, Some("model_artifact_incomplete"));
        assert!(shared.detail.contains("a, b, c and 2 more"));

        let mixed = combined_route_failure(vec![
            ("mlx:macos".to_owned(), incomplete("no worker")),
            ("candle:windows".to_owned(), missing()),
        ]);
        assert!(mixed.detail.contains("mlx:macos: no worker"));
        assert!(mixed
            .detail
            .contains("candle:windows: installed owner/model@abc"));
    }

    #[tokio::test]
    async fn receipted_install_verifies_pinned_files_omitted_by_legacy_receipt() {
        let _hf_cache = crate::tests::support::isolate_hf_cache();
        let root = tempfile::tempdir().unwrap();
        let (_, state) = crate::create_app_with_state(crate::tests::support::test_settings(&root))
            .expect("test API state");
        let (path, mut pinned, mut download) = receipted_install(&state, b"trusted");
        download["files"] = json!([]);
        let receipt_path = state
            .settings
            .data_dir
            .join("models")
            .join(safe_download_dir("owner/hash-once"))
            .join(".sceneworks-download-complete.json");
        let original_receipt = std::fs::read(&receipt_path).unwrap();
        // Backfilled whole-repository receipts omitted hidden files that were present in
        // the snapshot, like the user's JoyCaption install.
        for relative in [".gitattributes", "processor/config.json"] {
            let file = path.parent().unwrap().join(relative);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(&file, b"metadata").unwrap();
            pinned.push(PortableArtifactFile {
                relative_path: relative.into(),
                size_bytes: 8,
                sha256: format!(
                    "sha256:{}",
                    sceneworks_core::hashing::sha256_bytes(b"metadata")
                ),
            });
        }
        pinned.sort();
        let fixture = pinned.clone();
        *state.test_hooks.pinned_metadata_override.lock() =
            Some(std::sync::Arc::new(move |_, _, _| fixture.clone()));
        let member = capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect("valid pinned files omitted from an old receipt are still admitted");
        assert_eq!(member.files, pinned);
        assert_eq!(std::fs::read(&receipt_path).unwrap(), original_receipt);

        let omitted = path.parent().unwrap().join(".gitattributes");
        std::fs::write(&omitted, b"tampered").unwrap();
        let error = capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect_err("omitted files must still match their pinned content");
        assert!(error.detail.contains("files differ from the pinned source"));

        std::fs::remove_file(&omitted).unwrap();
        let error = capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect_err("a missing pinned file must not be excused by an old receipt");
        assert!(
            error.detail.contains("owner/hash-once@")
                && error.detail.contains("is missing files: .gitattributes."),
            "the refusal names the model and the missing file: {}",
            error.detail
        );

        std::fs::write(&omitted, b"metadata").unwrap();
        std::fs::write(path.parent().unwrap().join("unexpected.json"), b"extra").unwrap();
        let mut receipt: Value = serde_json::from_slice(&original_receipt).unwrap();
        receipt["resolvedFiles"]
            .as_array_mut()
            .unwrap()
            .push(json!("unexpected.json"));
        std::fs::write(&receipt_path, receipt.to_string()).unwrap();
        let error = capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect_err("receipt-only files must not expand the trusted pinned closure");
        assert!(error.detail.contains("files differ from the pinned source"));
    }

    #[tokio::test]
    async fn candle_device_format_cache_is_excluded_from_backfill_and_receipted_admission() {
        let _hf_cache = crate::tests::support::isolate_hf_cache();
        let root = tempfile::tempdir().unwrap();
        let (_, state) = crate::create_app_with_state(crate::tests::support::test_settings(&root))
            .expect("test API state");
        let (path, pinned, mut download) = receipted_install(&state, b"trusted");
        download["files"] = json!(["*"]);
        let snapshot = path.parent().unwrap();
        let sidecar_dir = snapshot
            .join("q4/transformer")
            .join(sceneworks_core::download_receipt::CANDLE_DEVICE_FORMAT_CACHE_DIR);
        std::fs::create_dir_all(&sidecar_dir).unwrap();
        let sidecar_rel = format!(
            "q4/transformer/{}/deadbeef.q4_1.safetensors",
            sceneworks_core::download_receipt::CANDLE_DEVICE_FORMAT_CACHE_DIR
        );
        std::fs::write(snapshot.join(&sidecar_rel), b"derived-sidecar").unwrap();

        let walked = crate::models::snapshot_files(snapshot);
        assert_eq!(walked, vec!["model.safetensors".to_owned()]);

        let fixture = pinned.clone();
        *state.test_hooks.pinned_metadata_override.lock() =
            Some(std::sync::Arc::new(move |_, _, _| fixture.clone()));

        let receipt_path = state
            .settings
            .data_dir
            .join("models")
            .join(safe_download_dir("owner/hash-once"))
            .join(".sceneworks-download-complete.json");
        let mut receipt: Value =
            serde_json::from_slice(&std::fs::read(&receipt_path).unwrap()).unwrap();
        receipt["resolvedFiles"]
            .as_array_mut()
            .unwrap()
            .push(json!(sidecar_rel));
        std::fs::write(&receipt_path, receipt.to_string()).unwrap();

        let member = capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect("derived .candle-device-format-v1 sidecars in receipts must self-heal");
        assert_eq!(member.files, pinned);

        std::fs::write(snapshot.join("q4/transformer/rogue.safetensors"), b"rogue").unwrap();
        receipt["resolvedFiles"]
            .as_array_mut()
            .unwrap()
            .push(json!("q4/transformer/rogue.safetensors"));
        std::fs::write(&receipt_path, receipt.to_string()).unwrap();
        let error = capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect_err("non-cache extra files in receipts must still fail closed");
        assert!(error.detail.contains("files differ from the pinned source"));
    }

    #[tokio::test]
    async fn receipted_install_is_hashed_once_while_its_stamp_is_unchanged() {
        let _hf_cache = crate::tests::support::isolate_hf_cache();
        let root = tempfile::tempdir().unwrap();
        let (_, state) = crate::create_app_with_state(crate::tests::support::test_settings(&root))
            .expect("test API state");
        let (path, pinned, download) = receipted_install(&state, b"trusted");
        let settled = std::time::SystemTime::now() - std::time::Duration::from_secs(10);
        settle_mtime(&path, settled);
        let start = reads(&path);
        assert_eq!(
            capture_receipted(&state, &pinned).unwrap(),
            Some(pinned.clone())
        );
        assert_eq!(reads(&path), start + 1, "the first check reads the file");
        assert_eq!(
            capture_receipted(&state, &pinned).unwrap(),
            Some(pinned.clone())
        );
        assert_eq!(
            reads(&path),
            start + 1,
            "a second job creation reads no bytes of the unchanged install"
        );
        // The admission path that job creation runs reuses the same verdict end to end.
        let fixture = pinned.clone();
        *state.test_hooks.pinned_metadata_override.lock() =
            Some(std::sync::Arc::new(move |_, _, _| fixture.clone()));
        let member = capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect("the unchanged install is admitted");
        assert_eq!(member.files, pinned);
        assert_eq!(
            reads(&path),
            start + 1,
            "job creation (on a blocking task) reads no bytes either"
        );

        // Same size with a new modification time and different bytes: re-hashed and refused with
        // the existing message (D7 drops ctime from VerifiedSourceCache).
        std::fs::write(&path, b"changed").unwrap();
        settle_mtime(&path, settled + std::time::Duration::from_secs(2));
        let before = reads(&path);
        let error = capture_receipted(&state, &pinned).expect_err("substitution is refused");
        assert!(
            error.detail.contains("files differ from the pinned source"),
            "{}",
            error.detail
        );
        assert_eq!(reads(&path), before + 1);
        let error = capture_download_member(&state, &download, ArtifactMemberRole::Primary, None)
            .await
            .expect_err("substitution is refused at admission");
        assert!(error.detail.contains("files differ from the pinned source"));
    }

    #[tokio::test]
    async fn a_worker_verdict_is_reused_by_api_admission() {
        let _hf_cache = crate::tests::support::isolate_hf_cache();
        let root = tempfile::tempdir().unwrap();
        let (_, state) = crate::create_app_with_state(crate::tests::support::test_settings(&root))
            .expect("test API state");
        let (path, pinned, _) = receipted_install(&state, b"trusted");
        settle_mtime(
            &path,
            std::time::SystemTime::now() - std::time::Duration::from_secs(10),
        );
        // The worker opens the host store with `VerifiedSourceCache::for_data_dir(data_dir)`.
        assert_eq!(
            VerifiedSourceCache::for_data_dir(&state.settings.data_dir)
                .verify(
                    &std::fs::canonicalize(&path).unwrap(),
                    &pinned[0].sha256,
                    &no_cancellation
                )
                .unwrap(),
            sceneworks_core::verified_source_cache::SourceVerification::Hashed
        );
        let start = reads(&path);
        assert_eq!(capture_receipted(&state, &pinned).unwrap(), Some(pinned));
        assert_eq!(reads(&path), start, "admission reused the worker's verdict");
    }

    #[tokio::test]
    async fn the_first_admission_after_a_download_reads_no_bytes() {
        let _hf_cache = crate::tests::support::isolate_hf_cache();
        let root = tempfile::tempdir().unwrap();
        let (_, state) = crate::create_app_with_state(crate::tests::support::test_settings(&root))
            .expect("test API state");
        let (path, pinned, _) = receipted_install(&state, b"trusted");
        let settled = std::time::SystemTime::now() - std::time::Duration::from_secs(10);
        settle_mtime(&path, settled);
        // The downloader stamps the blob before its own digest check and records the verdict
        // afterwards (`verify_file_sha256`), exactly these two calls.
        let cache = VerifiedSourceCache::for_data_dir(&state.settings.data_dir);
        let observed = cache
            .observe(&std::fs::canonicalize(&path).unwrap())
            .unwrap();
        assert!(cache.record_hashed(observed, &pinned[0].sha256).unwrap());
        let start = reads(&path);
        assert_eq!(
            capture_receipted(&state, &pinned).unwrap(),
            Some(pinned.clone())
        );
        assert_eq!(reads(&path), start, "the first job reads no bytes");
        // Modified after the download (new modification time): re-hashed and refused.
        std::fs::write(&path, b"changed").unwrap();
        settle_mtime(&path, settled + std::time::Duration::from_secs(2));
        let error = capture_receipted(&state, &pinned).expect_err("modified install is refused");
        assert!(error.detail.contains("files differ from the pinned source"));
        assert_eq!(reads(&path), start + 1);
    }

    #[test]
    fn local_source_capture_is_hashed_once_while_its_stamp_is_unchanged() {
        let root = tempfile::tempdir().unwrap();
        let (_verified, cache) = scratch_cache();
        let model = root.path().join("checkpoint");
        std::fs::create_dir_all(&model).unwrap();
        let weights = model.join("model.safetensors");
        std::fs::write(&weights, b"weights").unwrap();
        let settled = std::time::SystemTime::now() - std::time::Duration::from_secs(10);
        settle_mtime(&weights, settled);
        let roots = [root.path().to_path_buf()];
        let start = reads(&weights);
        let first = capture_local_source_files(&cache, &model, &roots).unwrap();
        assert_eq!(reads(&weights), start + 1);
        assert_eq!(
            capture_local_source_files(&cache, &model, &roots).unwrap(),
            first
        );
        assert_eq!(reads(&weights), start + 1, "no bytes are read again");
        std::fs::write(&weights, b"WEIGHTS").unwrap();
        settle_mtime(&weights, settled + std::time::Duration::from_secs(2));
        let changed = capture_local_source_files(&cache, &model, &roots).unwrap();
        assert_eq!(reads(&weights), start + 2);
        assert_ne!(changed, first, "the substituted bytes get their own digest");
    }

    #[test]
    fn vector_child_auto_keeps_only_parent_frozen_worker_routes() {
        let routes = BTreeMap::from([(
            "candle:linux".to_owned(),
            PortableRouteBinding {
                backend: "candle".to_owned(),
                platform: "linux".to_owned(),
                models: Vec::new(),
                expected_provider: None,
            },
        )]);
        let eligible = ["candle:linux", "candle:windows", "mlx:macos"];
        let selected = eligible
            .into_iter()
            .filter(|key| {
                frozen_vector_child_route(&routes, key, "auto")
                    .unwrap()
                    .is_some()
            })
            .collect::<Vec<_>>();
        assert_eq!(selected, ["candle:linux"]);
        assert!(frozen_vector_child_route(&routes, "candle:windows", "candle").is_err());
    }

    #[test]
    fn conversion_claims_prefer_authored_tier_across_workers() {
        let repo = "fixture/convert-base";
        let revision = "a".repeat(40);
        let row = SelectedRouteSource {
            model_slot: "modelManifestEntries/0".into(),
            component_id: "flux2_convert_base".into(),
            role: ArtifactMemberRole::RequiredComponent,
            source: SelectedSourceLocation::ConversionBorrow {
                repo: repo.into(),
                preferred_subdir: Some("bf16".into()),
            },
            selected_tier: None,
        };
        let claim = |tier: &str| {
            PortableSourceClaim::new(
                sceneworks_core::portable_sources::flux2_convert_base_claim_id(
                    repo, &revision, tier,
                )
                .expect("source ID"),
                PortableSourceProvenance::PinnedRepo {
                    repository: repo.into(),
                    revision: revision.clone(),
                },
                vec![PortableArtifactFile {
                    relative_path: "vae/weights.safetensors".into(),
                    size_bytes: 7,
                    sha256: format!(
                        "sha256:{}",
                        sceneworks_core::hashing::sha256_bytes(b"fixture")
                    ),
                }],
            )
            .expect("source claim")
        };
        let q4_worker = vec![claim("q4")];
        let bf16_worker = vec![claim("bf16")];
        assert!(
            conversion_claim_tier_rank(std::slice::from_ref(&row), &bf16_worker)
                < conversion_claim_tier_rank(std::slice::from_ref(&row), &q4_worker)
        );
    }

    #[test]
    fn registered_single_file_digest_claim_uses_content_hash_and_exact_ledger() {
        let file = PortableArtifactFile {
            relative_path: PathBuf::from("weights.safetensors"),
            size_bytes: 4,
            sha256: format!("sha256:{}", "a".repeat(64)),
        };
        let model = PortableModelBinding::new(
            "modelManifestEntry",
            "user_model",
            "mlx",
            "local",
            None,
            canonical_authored_options_sha256(&json!({})).unwrap(),
            vec![PortableArtifactMember {
                role: ArtifactMemberRole::Primary,
                component_id: None,
                source: PortableSourceIdentity::Digest {
                    sha256: file.sha256.clone(),
                },
                tier: None,
                files: vec![file.clone()],
            }],
        )
        .unwrap();
        let route = PortableRouteBinding::new("mlx", "macos", vec![model]).unwrap();
        let claim_id = sceneworks_core::portable_sources::registered_digest_claim_id(
            "model",
            "user_model",
            None,
            &portable_file_ledger_sha256(std::slice::from_ref(&file)).unwrap(),
        )
        .unwrap();
        let claim = PortableSourceClaim::new(
            claim_id,
            PortableSourceProvenance::OperatorOverride,
            vec![file],
        )
        .unwrap();
        assert_ne!(claim.closure_sha256, claim.files[0].sha256);
        assert!(replay_route_claims_match(
            &route,
            &JsonObject::new(),
            std::slice::from_ref(&claim)
        )
        .is_ok());
        let mut changed = claim;
        changed.files[0].size_bytes += 1;
        assert!(replay_route_claims_match(&route, &JsonObject::new(), &[changed]).is_err());
    }

    /// Two workers with complementary partial advertisements: neither binds the route, so both
    /// sources must be challenged. Flattening the claim sets across workers found both members
    /// "advertised", challenged nobody, and left the request refused for good.
    #[test]
    fn complementary_partial_advertisements_still_challenge_every_missing_source() {
        let member_and_claim = |slot: &str, model_id: &str, byte: &str| {
            let file = PortableArtifactFile {
                relative_path: PathBuf::from(format!("{model_id}.safetensors")),
                size_bytes: 4,
                sha256: format!("sha256:{}", byte.repeat(64)),
            };
            let model = PortableModelBinding::new(
                slot,
                model_id,
                "candle",
                "local",
                None,
                canonical_authored_options_sha256(&json!({})).unwrap(),
                vec![PortableArtifactMember {
                    role: ArtifactMemberRole::Primary,
                    component_id: None,
                    source: PortableSourceIdentity::Digest {
                        sha256: portable_closure_sha256(std::slice::from_ref(&file)).unwrap(),
                    },
                    tier: None,
                    files: vec![file.clone()],
                }],
            )
            .unwrap();
            let claim = PortableSourceClaim::new(
                sceneworks_core::portable_sources::registered_digest_claim_id(
                    "model",
                    model_id,
                    None,
                    &portable_file_ledger_sha256(std::slice::from_ref(&file)).unwrap(),
                )
                .unwrap(),
                PortableSourceProvenance::OperatorOverride,
                vec![file],
            )
            .unwrap();
            (model, claim)
        };
        let (base, base_claim) = member_and_claim("modelManifestEntry", "imported_base", "a");
        let (adapter, adapter_claim) =
            member_and_claim("modelManifestEntries/0", "local_adapter", "b");
        let route = PortableRouteBinding::new("candle", "windows", vec![base, adapter]).unwrap();
        let worker_a = vec![base_claim.clone()];
        let worker_b = vec![adapter_claim.clone()];
        let sets = vec![
            PortableClaimSet::new(worker_a.clone()),
            PortableClaimSet::new(worker_b.clone()),
        ];
        assert!(sets.iter().all(|claims| replay_route_claims_match(
            &route,
            &JsonObject::new(),
            claims
        )
        .is_err()));

        let missing = unclaimed_digest_members(&route, &JsonObject::new(), &sets);
        let missing_ids = missing.iter().map(|(id, _)| id.clone()).collect::<Vec<_>>();
        assert!(
            missing_ids.contains(&base_claim.source_id)
                && missing_ids.contains(&adapter_claim.source_id),
            "each worker's missing source is challenged: {missing_ids:?}"
        );
        // A worker advertising the whole closure leaves nothing to challenge.
        let complete = vec![PortableClaimSet::new(vec![base_claim, adapter_claim])];
        assert!(unclaimed_digest_members(&route, &JsonObject::new(), &complete).is_empty());
    }

    #[test]
    fn registered_pose_overlay_replay_requires_the_same_worker_claim() {
        let file = |name: &str, byte: &str| PortableArtifactFile {
            relative_path: PathBuf::from(name),
            size_bytes: 4,
            sha256: format!("sha256:{}", byte.repeat(64)),
        };
        let primary = file("model.safetensors", "a");
        let overlay = file("pose.safetensors", "b");
        let member =
            |role, component_id: Option<&str>, file: PortableArtifactFile| PortableArtifactMember {
                role,
                component_id: component_id.map(str::to_owned),
                source: PortableSourceIdentity::Digest {
                    sha256: file.sha256.clone(),
                },
                tier: None,
                files: vec![file],
            };
        let model = PortableModelBinding::new(
            "modelManifestEntry",
            "krea_2_turbo",
            "mlx",
            "local",
            None,
            canonical_authored_options_sha256(&json!({})).unwrap(),
            vec![
                member(ArtifactMemberRole::Primary, None, primary.clone()),
                member(
                    ArtifactMemberRole::Control,
                    Some("strict_control"),
                    overlay.clone(),
                ),
            ],
        )
        .unwrap();
        let route = PortableRouteBinding::new("mlx", "macos", vec![model]).unwrap();
        let claim = |kind, id, file: PortableArtifactFile| {
            let ledger = portable_file_ledger_sha256(std::slice::from_ref(&file)).unwrap();
            PortableSourceClaim::new(
                sceneworks_core::portable_sources::registered_digest_claim_id(
                    kind, id, None, &ledger,
                )
                .unwrap(),
                PortableSourceProvenance::OperatorOverride,
                vec![file],
            )
            .unwrap()
        };
        let model_claim = claim("model", "krea_2_turbo", primary);
        let overlay_claim = claim("control", "pose-approved", overlay);
        let payload = json!({"advanced":{"controlWeights":{
            "overlayId":"pose-approved", "path":"/api-host/pose.safetensors",
            "_catalogAuthorized":true
        }}})
        .as_object()
        .unwrap()
        .clone();
        assert!(replay_route_claims_match(
            &route,
            &payload,
            &[model_claim.clone(), overlay_claim.clone()]
        )
        .is_ok());
        assert!(
            replay_route_claims_match(&route, &payload, std::slice::from_ref(&model_claim))
                .is_err()
        );
        let mut changed = payload.clone();
        changed["advanced"]["controlWeights"]["overlayId"] = json!("pose-other");
        assert!(
            replay_route_claims_match(&route, &changed, &[model_claim, overlay_claim]).is_err()
        );
    }

    #[test]
    fn frozen_replay_uses_original_immutable_dynamic_revision() {
        let old = "a".repeat(40);
        let file = PortableArtifactFile {
            relative_path: PathBuf::from("weights.safetensors"),
            size_bytes: 4,
            sha256: format!("sha256:{}", "b".repeat(64)),
        };
        let member = |role, component_id, repo: &str| PortableArtifactMember {
            role,
            component_id,
            source: PortableSourceIdentity::Revision {
                identity: ArtifactIdentity::pinned(repo, &old, "default").unwrap(),
            },
            tier: Some("default".to_owned()),
            files: vec![file.clone()],
        };
        let model = PortableModelBinding::new(
            "modelManifestEntry",
            "model",
            "mlx",
            "default",
            Some("default".to_owned()),
            canonical_authored_options_sha256(&json!({})).unwrap(),
            vec![
                member(ArtifactMemberRole::Primary, None, "owner/base"),
                member(
                    ArtifactMemberRole::Control,
                    Some("dynamic_control".to_owned()),
                    "owner/control",
                ),
            ],
        )
        .unwrap();
        assert_eq!(
            frozen_revision_for_source(
                Some(&model),
                &ArtifactMemberRole::Control,
                "dynamic_control",
                "owner/control"
            )
            .unwrap(),
            Some(old)
        );
        assert!(frozen_revision_for_source(
            Some(&model),
            &ArtifactMemberRole::Control,
            "dynamic_control",
            "owner/substitute"
        )
        .is_err());
    }

    #[test]
    fn local_produced_closure_excludes_mutable_receipt_files() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("weights.safetensors"), b"weight").unwrap();
        for marker in [
            ".sceneworks-artifact-provenance.json",
            ".sceneworks-artifact-provenance.lock",
            ".sceneworks-produced-artifact.json",
            ".sceneworks-produced-artifact.lock",
        ] {
            std::fs::write(root.path().join(marker), b"mutable").unwrap();
        }
        let (_verified, cache) = scratch_cache();
        let files =
            capture_local_source_files(&cache, root.path(), &[root.path().to_path_buf()]).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].relative_path, PathBuf::from("weights.safetensors"));
    }

    #[cfg(unix)]
    #[test]
    fn linked_local_sources_keep_loader_names_and_stay_confined() {
        use std::os::unix::fs::symlink;

        let root = tempfile::tempdir().unwrap();
        let install = root.path().join("models/mlx/anima_base/bf16");
        std::fs::create_dir_all(install.join("vae")).unwrap();
        std::fs::write(install.join("dit.safetensors"), b"packed dit").unwrap();
        // A converted install borrows its dense VAE and text encoder as absolute symlinks into a
        // managed root OUTSIDE the selected source (the HF cache under the same data dir).
        let borrowed = root.path().join("models/hf-cache/borrowed");
        std::fs::create_dir_all(borrowed.join("text_encoder")).unwrap();
        std::fs::write(borrowed.join("vae.safetensors"), b"borrowed vae").unwrap();
        std::fs::write(
            borrowed.join("text_encoder/model.safetensors"),
            b"borrowed text encoder",
        )
        .unwrap();
        symlink(
            borrowed.join("vae.safetensors"),
            install.join("vae/qwen_image_vae.safetensors"),
        )
        .unwrap();
        symlink(borrowed.join("text_encoder"), install.join("text_encoder")).unwrap();

        let digest = |path: std::path::PathBuf| {
            format!(
                "sha256:{}",
                sceneworks_core::hashing::sha256_file(&path).unwrap()
            )
        };
        // Linked files — and the contents of a linked directory — keep their loader-visible
        // in-source names, hashed through the link target's bytes.
        let expected = [
            (
                PathBuf::from("dit.safetensors"),
                std::fs::metadata(install.join("dit.safetensors"))
                    .unwrap()
                    .len(),
                digest(install.join("dit.safetensors")),
            ),
            (
                PathBuf::from("text_encoder/model.safetensors"),
                std::fs::metadata(borrowed.join("text_encoder/model.safetensors"))
                    .unwrap()
                    .len(),
                digest(borrowed.join("text_encoder/model.safetensors")),
            ),
            (
                PathBuf::from("vae/qwen_image_vae.safetensors"),
                std::fs::metadata(borrowed.join("vae.safetensors"))
                    .unwrap()
                    .len(),
                digest(borrowed.join("vae.safetensors")),
            ),
        ];
        let (_verified, cache) = scratch_cache();
        let actual = capture_local_source_files(&cache, &install, &[root.path().to_path_buf()])
            .unwrap()
            .into_iter()
            .map(|file| (file.relative_path, file.size_bytes, file.sha256))
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);

        // A link whose target escapes every managed root stays refused before any read.
        let escape = tempfile::tempdir().unwrap();
        std::fs::write(escape.path().join("escape.safetensors"), b"outside").unwrap();
        symlink(
            escape.path().join("escape.safetensors"),
            install.join("escaped.safetensors"),
        )
        .unwrap();
        let error = capture_local_source_files(&cache, &install, &[root.path().to_path_buf()])
            .unwrap_err()
            .detail;
        assert!(
            error.contains("outside every managed root"),
            "escaping link must stay refused: {error}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn hf_blob_symlink_file_keeps_loader_filename_and_stay_confined() {
        use std::os::unix::fs::symlink;

        let root = tempfile::tempdir().unwrap();
        let hub = root.path().join("hub");
        let repo_root = hub.join("models--conradlocke--krea2-identity-edit");
        let blobs = repo_root.join("blobs");
        let snapshot = repo_root
            .join("snapshots")
            .join("89e9e7a200000000000000000000000000000000");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        let blob = blobs.join("6adf9a69cc9502d286db7b69964d37da7e9cfe4b05b4d004bc275f087d3fd3cf");
        std::fs::write(&blob, b"krea2 identity edit adapter bytes").unwrap();
        let link = snapshot.join("krea2_identity_edit_v1_2.safetensors");
        symlink(
            Path::new(
                "../../blobs/6adf9a69cc9502d286db7b69964d37da7e9cfe4b05b4d004bc275f087d3fd3cf",
            ),
            &link,
        )
        .unwrap();

        let (_verified, cache) = scratch_cache();
        let captured =
            capture_local_source_files(&cache, &link, std::slice::from_ref(&hub)).unwrap();
        assert_eq!(captured.len(), 1);
        assert_eq!(
            captured[0].relative_path,
            PathBuf::from("krea2_identity_edit_v1_2.safetensors"),
            "HF snapshot->blob symlink must freeze the loader-visible .safetensors filename"
        );
        assert_eq!(captured[0].size_bytes, 33);

        // An outside symlink pointing inward into a managed blob must not spoof its filename.
        let outside = tempfile::tempdir().unwrap();
        let spoof = outside.path().join("spoofed.safetensors");
        symlink(&blob, &spoof).unwrap();
        let fallback = capture_local_source_files(&cache, &spoof, &[hub]).unwrap();
        assert_eq!(
            fallback[0].relative_path,
            PathBuf::from("6adf9a69cc9502d286db7b69964d37da7e9cfe4b05b4d004bc275f087d3fd3cf")
        );
    }

    /// SW-7033 Tier 2 (MLX flux_dev, seed 33111): an image request that names no tier ran the
    /// worker's implicit q8 default on main before the registry (q8 installed), but the binding
    /// froze the catalog's default DOWNLOAD (q4), so the same request rendered a different tier.
    /// The binding must freeze the tier the worker would run: q8 clamped up to the quality floor,
    /// falling back q8 → bf16 → q4 to an installed tier; the default download only when none is.
    #[tokio::test]
    async fn an_unselected_standard_tier_image_freezes_the_workers_implicit_tier() {
        let _hf_cache = crate::tests::support::isolate_hf_cache();
        let root = tempfile::tempdir().unwrap();
        let (_, state) = crate::create_app_with_state(crate::tests::support::test_settings(&root))
            .expect("test API state");
        let entry = Value::Object(
            sceneworks_core::builtin_manifests::builtin_model_entry("flux_dev")
                .expect("flux_dev is registered")
                .clone(),
        );
        let primary = entry["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["variant"] == "q4")
            .expect("flux_dev q4 download");
        let repo = primary["repo"].as_str().unwrap();
        let revision = primary["revision"].as_str().unwrap();
        let install = |tier: &str| {
            let snapshot = sceneworks_core::hf_home::huggingface_repo_cache_path(
                &state.settings.data_dir,
                repo,
            )
            .unwrap()
            .join("snapshots")
            .join(revision)
            .join(tier);
            for file in ["transformer/model.safetensors", "vae/model.safetensors"] {
                let path = snapshot.join(file);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, b"weights").unwrap();
            }
        };
        let unselected = json!({"model":"flux_dev","mode":"text_to_image","prompt":"p"});
        let unselected = unselected.as_object().unwrap();
        let variant = |job_type: &JobType, payload: &JsonObject, slot: &str| {
            let options = RouteOptionFacts::from_payload_syntax(payload);
            slot_requested_variant(&state, job_type, payload, slot, &entry, None, &options)
        };
        let image = JobType::ImageGenerate;

        // Nothing installed: keep the catalog default download.
        assert_eq!(variant(&image, unselected, "modelManifestEntry"), None);
        install("q4");
        assert_eq!(
            variant(&image, unselected, "modelManifestEntry").as_deref(),
            Some("q4"),
            "only q4 installed: the worker's fallback lands on q4"
        );
        install("q8");
        assert_eq!(
            variant(&image, unselected, "modelManifestEntry").as_deref(),
            Some("q8"),
            "q8 installed: the implicit default is q8, not the q4 default download"
        );
        install("bf16");
        assert_eq!(
            variant(&image, unselected, "modelManifestEntry").as_deref(),
            Some("q8")
        );
        // An explicit tier is always the request's own.
        let explicit = json!({"model":"flux_dev","advanced":{"mlxQuantize":4}});
        assert_eq!(
            variant(&image, explicit.as_object().unwrap(), "modelManifestEntry").as_deref(),
            Some("q4")
        );
        // Only the primary image slot of an image job takes the implicit image default.
        assert_eq!(variant(&image, unselected, "baseModelManifestEntry"), None);
        assert_eq!(
            variant(&JobType::VideoGenerate, unselected, "modelManifestEntry"),
            None
        );
        // The frozen closure then names that tier's files only.
        let selected = selected_portable_model_artifact_closure(
            &entry,
            "mlx",
            "macos",
            variant(&image, unselected, "modelManifestEntry").as_deref(),
            unselected,
        )
        .unwrap();
        let primary_files = selected["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| !is_co_requisite_download(row))
            .flat_map(|row| row["files"].as_array().unwrap().clone())
            .collect::<Vec<_>>();
        assert_eq!(primary_files, vec![json!("q8/*")]);
    }

    #[test]
    fn allowed_local_roots_include_data_hf_cache_and_external_roots() {
        // SW-7030 (review 4533400131): the configured HF cache is a managed
        // capture root even when it lives outside the data dir.
        let _hf_cache = crate::tests::support::isolate_hf_cache();
        let data_dir = PathBuf::from("/srv/sceneworks/data");
        let external = vec![PathBuf::from("/mnt/comfyui/models")];
        let roots = allowed_local_roots_for(&data_dir, &external);
        assert!(roots.contains(&data_dir));
        assert!(roots.contains(
            &sceneworks_core::hf_home::model_source_library(&data_dir)
                .root()
                .to_path_buf()
        ));
        assert!(roots.contains(&PathBuf::from("/mnt/comfyui/models")));
    }

    #[test]
    fn authored_projection_keeps_choices_without_local_paths_or_credentials() {
        let payload = json!({
            "model":"flux_schnell", "prompt":"red kite", "variant":"q4",
            "baseSubdir":"bf16", "modelNameOrPath":"/host/private/checkpoint",
            "modelManifestEntry":{"id":"flux_schnell","paths":{"model":"/host/a"}},
            "advanced":{"modelPath":"/host/a","quantTier":"q4"},
            "loras":[{"id":"style","weight":0.6,"installedPath":"/host/loras/style.safetensors"}],
            "phase":{"loras":[{"id":"detail","source":{"path":"/host/b"}}]},
            "accessToken":"private"
        });
        let actual = portable_authored_options(payload.as_object().unwrap());
        assert_eq!(actual["model"], "flux_schnell");
        assert!(actual.get("prompt").is_none());
        assert_eq!(actual["advanced"]["quantTier"], "q4");
        assert_eq!(actual["baseSubdir"], "bf16");
        assert_eq!(actual["loras"][0]["id"], "style");
        assert_eq!(actual["phase"]["loras"][0]["id"], "detail");
        let encoded = actual.to_string();
        assert!(!encoded.contains("/host"));
        assert!(!encoded.contains("private"));
        assert!(!encoded.contains("modelManifestEntry"));
    }

    #[test]
    fn duplicate_model_ids_keep_distinct_carrier_slots() {
        let payload = json!({
            "modelManifestEntry":{"id":"same"},
            "baseModelManifestEntry":{"id":"same"},
            "modelManifestEntries":[{"id":"same"},{"id":"other"}]
        });
        let slots = payload_model_entries(payload.as_object().unwrap())
            .unwrap()
            .into_iter()
            .map(|(slot, _)| slot)
            .collect::<Vec<_>>();
        assert_eq!(
            slots,
            [
                "modelManifestEntry",
                "baseModelManifestEntry",
                "modelManifestEntries/0",
                "modelManifestEntries/1"
            ]
        );
    }

    #[test]
    fn local_content_identity_is_root_independent_and_detects_substitution() {
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();
        for root in [first.path(), second.path()] {
            let model = root.join("checkpoint");
            std::fs::create_dir_all(&model).unwrap();
            std::fs::write(model.join("model.safetensors"), b"same weights").unwrap();
            std::fs::write(model.join("config.json"), b"same config").unwrap();
        }
        let (_verified, cache) = scratch_cache();
        let first_files = capture_local_source_files(
            &cache,
            &first.path().join("checkpoint"),
            &[first.path().to_path_buf()],
        )
        .unwrap();
        let second_files = capture_local_source_files(
            &cache,
            &second.path().join("checkpoint"),
            &[second.path().to_path_buf()],
        )
        .unwrap();
        assert_eq!(first_files, second_files);
        assert_eq!(
            portable_closure_sha256(&first_files).unwrap(),
            portable_closure_sha256(&second_files).unwrap()
        );
        std::fs::write(
            second.path().join("checkpoint/model.safetensors"),
            b"other weights",
        )
        .unwrap();
        let changed = capture_local_source_files(
            &cache,
            &second.path().join("checkpoint"),
            &[second.path().to_path_buf()],
        )
        .unwrap();
        assert_ne!(first_files, changed);
    }

    #[test]
    fn alternate_local_root_must_match_the_complete_pinned_tier() {
        let file = |path: &str, digest: &str| PortableArtifactFile {
            relative_path: PathBuf::from(path),
            size_bytes: 1,
            sha256: format!("sha256:{}", digest.repeat(64)),
        };
        let pinned = vec![
            file("bf16/config.json", "a"),
            file("bf16/model.safetensors", "b"),
        ];
        let alternate = vec![file("config.json", "a"), file("model.safetensors", "b")];
        assert!(matches_pinned_closure(&alternate, &pinned));
        assert!(!matches_pinned_closure(&alternate[..1], &pinned));
        let substituted = vec![file("config.json", "a"), file("model.safetensors", "c")];
        assert!(!matches_pinned_closure(&substituted, &pinned));
    }

    #[test]
    fn selected_overlay_keeps_choice_but_scrubs_local_locator() {
        let payload = json!({
            "advanced": {"controlWeights": {
                "overlayId":"pose-approved", "path":"/host/private/overlay.safetensors",
                "repo":"approved/pose", "revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            }}
        });
        let portable = portable_authored_options(payload.as_object().unwrap());
        assert_eq!(
            portable["advanced"]["controlWeights"]["overlayId"],
            "pose-approved"
        );
        assert!(portable["advanced"]["controlWeights"].get("path").is_none());
        assert!(!portable.to_string().contains("/host/private"));
    }

    #[test]
    fn duplicate_prompt_change_keeps_source_choice_but_adapter_change_does_not() {
        let original = json!({
            "model":"flux_schnell", "prompt":"red kite", "seed":1,
            "loras":[{"id":"style-a","weight":0.4,"path":"/root/a"}],
            "workflow":{"id":"generated-1","rasterStage":{"model":"flux_schnell"}}
        });
        let changed_prompt = json!({
            "model":"flux_schnell", "prompt":"blue kite", "seed":2,
            "loras":[{"id":"style-a","weight":0.9,"path":"/other-root/a"}],
            "workflow":{"id":"generated-2","rasterStage":{"model":"flux_schnell"}}
        });
        assert_eq!(
            portable_authored_options(original.as_object().unwrap()),
            portable_authored_options(changed_prompt.as_object().unwrap())
        );
        let changed_adapter = json!({
            "model":"flux_schnell", "loras":[{"id":"style-b","path":"/root/b"}]
        });
        assert_ne!(
            portable_authored_options(original.as_object().unwrap()),
            portable_authored_options(changed_adapter.as_object().unwrap())
        );
    }

    #[test]
    fn duplicate_krea_convrot_change_requires_fresh_source_choice() {
        let ordinary = json!({
            "model":"krea_2_turbo", "prompt":"red kite",
            "advanced":{"convRot":false}
        });
        let changed_prompt = json!({
            "model":"krea_2_turbo", "prompt":"blue kite",
            "advanced":{"convRot":false}
        });
        let convrot = json!({
            "model":"krea_2_turbo", "prompt":"red kite",
            "advanced":{"convRot":true}
        });
        let source = portable_authored_options(ordinary.as_object().unwrap());
        assert_eq!(
            source,
            portable_authored_options(changed_prompt.as_object().unwrap())
        );
        assert_ne!(
            source,
            portable_authored_options(convrot.as_object().unwrap())
        );
    }

    #[test]
    fn duplicate_yue2_decoder_change_requires_fresh_source_choice() {
        let ordinary = json!({
            "model":"yue2", "prompt":"red kite",
            "yue2":{"kind":"create","lyrics":"la","computePolicy":"bf16",
                     "decoder":"legacy","runId":"yue2run_one"}
        });
        // A duplicate rewrites the prompt and mints a fresh run id: neither is a source choice.
        let changed_prompt = json!({
            "model":"yue2", "prompt":"blue kite",
            "yue2":{"kind":"create","lyrics":"la","computePolicy":"bf16",
                     "decoder":"legacy","runId":"yue2run_two"}
        });
        let decoder = json!({
            "model":"yue2", "prompt":"red kite",
            "yue2":{"kind":"create","lyrics":"la","computePolicy":"bf16",
                     "decoder":"standard","runId":"yue2run_one"}
        });
        let source = portable_authored_options(ordinary.as_object().unwrap());
        // Only the decoder is source-affecting inside the block (the worker's
        // `selected_portable_model_artifact_closure` reads it as the VAE choice).
        assert_eq!(source["yue2"], json!({"decoder":"legacy"}));
        assert_eq!(
            source,
            portable_authored_options(changed_prompt.as_object().unwrap())
        );
        assert_ne!(
            source,
            portable_authored_options(decoder.as_object().unwrap())
        );
    }

    #[test]
    fn pid_source_override_is_authored_without_physical_locator() {
        let original = json!({"advanced":{
            "usePid":true,
            "pidCheckpoint":{"repo":"owner/first","filename":"first.safetensors","path":"/private/a"},
            "pidGemma":"owner/gemma"
        }});
        let changed = json!({"advanced":{
            "usePid":true,
            "pidCheckpoint":{"repo":"owner/second","filename":"first.safetensors","path":"/private/b"},
            "pidGemma":"owner/gemma"
        }});
        let first = portable_authored_options(original.as_object().unwrap());
        let second = portable_authored_options(changed.as_object().unwrap());
        assert_eq!(first["advanced"]["pidCheckpoint"]["repo"], "owner/first");
        assert!(!first.to_string().contains("/private"));
        assert_ne!(first, second);
    }

    #[test]
    fn request_model_override_precedes_manifest_path_only_for_primary_slot() {
        let payload = json!({"advanced":{"modelPath":"/new/root/model"}});
        let options = RouteOptionFacts::from_payload_syntax(payload.as_object().unwrap());
        let entry = json!({"modelPath":"/old/root/model"});
        assert_eq!(
            selected_primary_override(&options, &entry, true, false),
            Some(PathBuf::from("/new/root/model"))
        );
        assert_eq!(
            selected_primary_override(&options, &entry, false, false),
            Some(PathBuf::from("/old/root/model"))
        );
        assert_eq!(
            selected_primary_override(&options, &entry, true, true),
            None,
            "a training plan's verified base path cannot be replaced by a generation override"
        );
    }

    #[test]
    fn training_plan_freezes_native_base_tier_instead_of_generation_default() {
        for (base, kernel, expected) in [
            ("z_image_turbo", "z_image_lora", "bf16"),
            ("ltx_2_3", "ltx_mlx_lora", "q4"),
            ("ltx_2_5", "ltx25_mlx_lora", "q4"),
        ] {
            let payload = json!({"plan":{"target":{
                "baseModel":base,"kernel":kernel,"baseModelPath":"/approved/snapshot"
            }}});
            let selected =
                training_base_selection(&JobType::LoraTrain, payload.as_object().unwrap(), base)
                    .unwrap()
                    .unwrap();
            assert_eq!(selected.tier, expected, "{base}");
        }
    }

    #[test]
    fn training_authored_choice_binds_target_and_repa_without_host_path() {
        let payload = json!({"plan":{
            "target":{
                "targetId":"iris_repa", "kernel":"iris_mlx_lora",
                "baseModel":"iris_3b", "baseModelPath":"/host/private/base"
            },
            "config":{"advanced":{"iris":{"repa":{"weight":0.5}}}}
        }});
        let options = portable_authored_options(payload.as_object().unwrap());
        assert_eq!(options["trainingBaseModel"], "iris_3b");
        assert_eq!(options["trainingKernel"], "iris_mlx_lora");
        assert_eq!(options["irisRepaSelected"], true);
        assert!(!options.to_string().contains("/host/private"));
    }

    #[test]
    fn archived_training_repa_projection_preserves_numeric_presence() {
        let project = |repa: Value| {
            let payload = json!({"plan":{
                "target":{"baseModel":"iris_3b"},
                "config":{"advanced":{"iris":{"repa":repa}}}
            }});
            portable_authored_options(payload.as_object().unwrap())
        };
        assert_eq!(project(json!({"weight":0.5}))["irisRepaSelected"], true);
        assert_eq!(project(json!({"weight":0}))["irisRepaSelected"], false);
        assert_eq!(project(json!({"weight":-0.5}))["irisRepaSelected"], false);
        for repa in [
            json!({}),
            json!({"weight":null}),
            json!({"weight":"0.5"}),
            json!({"weight":[]}),
            json!("malformed"),
        ] {
            assert!(project(repa).get("irisRepaSelected").is_none());
        }
    }

    #[test]
    fn catalog_analysis_requires_explicit_model_free_flags() {
        assert!(!model_free_job(
            &JobType::CatalogAnalysis,
            &JsonObject::new()
        ));
        let no_models = json!({
            "structuredAnalysisEnabled":false,
            "visionAnalysisEnabled":false,
            "semanticEmbeddingsEnabled":false
        });
        assert!(model_free_job(
            &JobType::CatalogAnalysis,
            no_models.as_object().unwrap()
        ));
    }

    #[test]
    fn preview_person_jobs_are_model_free_while_real_runs_freeze_bindings() {
        // A procedural preview (`preview: true`) runs the CPU utility placeholder and
        // loads no model bytes, so admission freezes no binding for it — even though the
        // request still carries the detector/segmenter catalog entries. The real run
        // keeps its binding.
        let preview = json!({"sourceAssetId":"asset", "preview":true});
        assert!(model_free_job(
            &JobType::PersonDetect,
            preview.as_object().unwrap()
        ));
        assert!(model_free_job(
            &JobType::PersonTrack,
            preview.as_object().unwrap()
        ));
        let real = json!({"sourceAssetId":"asset", "preview":false});
        assert!(!model_free_job(
            &JobType::PersonDetect,
            real.as_object().unwrap()
        ));
        assert!(!model_free_job(
            &JobType::PersonTrack,
            real.as_object().unwrap()
        ));
    }

    #[tokio::test]
    async fn mutable_custom_repo_head_is_frozen_to_each_immutable_file_closure() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let first = "a".repeat(40);
        let second = "b".repeat(40);
        let first_for_server = first.clone();
        let second_for_server = second.clone();
        let server = tokio::spawn(async move {
            for request_number in 0..4 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = [0u8; 4096];
                let count = stream.read(&mut request).await.unwrap();
                let request = String::from_utf8_lossy(&request[..count]);
                let revision = if request_number < 2 {
                    &first_for_server
                } else {
                    &second_for_server
                };
                let body = if request.contains("/revision/main") {
                    serde_json::json!({"sha":revision}).to_string()
                } else {
                    assert!(request.contains(&format!("/tree/{revision}")));
                    let oid = if request_number < 2 {
                        "1".repeat(64)
                    } else {
                        "2".repeat(64)
                    };
                    serde_json::json!([{
                        "path":"diffusion_pytorch_model.safetensors",
                        "size":4,
                        "lfs":{"oid":oid}
                    }])
                    .to_string()
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(), body
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });
        let client = reqwest::Client::new();
        let first_revision =
            resolve_dynamic_hf_revision_with_client(&client, &base, None, "owner/control", "main")
                .await
                .unwrap();
        let first_files = resolve_pinned_hf_files(
            &client,
            &base,
            None,
            "owner/control",
            &first_revision,
            &["*".to_owned()],
        )
        .await
        .unwrap();
        let second_revision =
            resolve_dynamic_hf_revision_with_client(&client, &base, None, "owner/control", "main")
                .await
                .unwrap();
        let second_files = resolve_pinned_hf_files(
            &client,
            &base,
            None,
            "owner/control",
            &second_revision,
            &["*".to_owned()],
        )
        .await
        .unwrap();
        server.await.unwrap();
        assert_eq!(first_revision, first);
        assert_eq!(second_revision, second);
        assert_ne!(
            selected_detail_weight_file(&first_files).unwrap(),
            selected_detail_weight_file(&second_files).unwrap()
        );
    }

    #[test]
    fn detail_custom_source_freezes_one_deterministic_visible_weight_file() {
        let file = |path: &str| PortableArtifactFile {
            relative_path: PathBuf::from(path),
            size_bytes: 4,
            sha256: format!("sha256:{}", "a".repeat(64)),
        };
        let files = [
            file("z/model.safetensors"),
            file("._sidecar.safetensors"),
            file("a/model.safetensors"),
            file("config.json"),
        ];
        assert_eq!(
            selected_detail_weight_file(&files).unwrap().relative_path,
            PathBuf::from("a/model.safetensors")
        );
    }

    #[tokio::test]
    async fn server_owned_kolors_ref_resolves_to_immutable_commit() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let expected = "c".repeat(40);
        let expected_for_server = expected.clone();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 4096];
            let count = stream.read(&mut request).await.unwrap();
            let request = String::from_utf8_lossy(&request[..count]);
            assert!(request
                .contains("/api/models/Kwai-Kolors/Kolors-IP-Adapter-Plus/revision/refs%2Fpr%2F4"));
            let body = serde_json::json!({"sha":expected_for_server}).to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(), body
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        });
        let revision = resolve_dynamic_hf_revision_with_client(
            &reqwest::Client::new(),
            &base,
            None,
            "Kwai-Kolors/Kolors-IP-Adapter-Plus",
            "refs/pr/4",
        )
        .await
        .unwrap();
        server.await.unwrap();
        assert_eq!(revision, expected);
    }
}
