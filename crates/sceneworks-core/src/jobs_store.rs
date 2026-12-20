use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use parking_lot::Mutex;
use rusqlite::{
    params, params_from_iter, Connection, OptionalExtension, Row, ToSql, Transaction,
    TransactionBehavior,
};
use serde::de::DeserializeOwned;
use serde_json::{Map, Number, Value};
use subtle::ConstantTimeEq;

use crate::contracts::{
    ContractNumber, ExtraFields, GenerationMetrics, GenerationMetricsRow, JobSnapshot, JobStatus,
    JobType, JsonObject, ProgressStage, QueueSummary, WorkerCapability, WorkerSnapshot,
    WorkerStatus, WorkerUtilizationSnapshot,
};
use crate::model_artifacts::portable_binding::{
    validate_portable_source_claims, PortableSourceClaim,
};
use crate::store_util::{ensure_column, parse_string_enum, random_hex, sql_int, unsigned_int};
use crate::time::{format_unix_seconds, now_unix_seconds, parse_utc_seconds, utc_now};

/// One worker's parsed private source claims, shared rather than copied: a set can hold
/// thousands of claims (MBs of JSON), and admission consults it several times per submission.
pub type PortableClaimSet = std::sync::Arc<Vec<PortableSourceClaim>>;

/// Parsed claim sets kept at most; see `JobsStore::portable_claim_cache`.
const PORTABLE_CLAIM_CACHE_MAX_WORKERS: usize = 64;

/// Server-minted, claim-only proof for an import worker. Never project this payload field to HTTP.
pub const IMPORT_CLAIM_CAPABILITY_KEY: &str = "importClaimCapability";

// Saved LoRA runs are training work, independent of the disposable queue view: completed runs
// (continued with more steps) and canceled, interrupted or checkpointed failed runs (resumed
// from their last checkpoint). A stopped run that a retry has superseded is not saved work any more: the retry
// is a new job carrying `source_job_id`, and it owns the run's output from then on. Only a
// retry links a stopped run (a continuation requires a completed source), so a completed run
// stays saved however many continuations it has. A run the user removed from the saved list
// (`history_removed_at`) is ordinary queue history again, so retention purges it in time. The
// outer table must be unaliased `jobs`.
const SAVED_LORA_RUN_SQL: &str = "type = 'lora_train' and history_removed_at is null \
    and json_extract(payload_json, '$.dryRun') = 0 \
    and json_extract(payload_json, '$.plan.target.outputKind') = 'lora' \
    and (status = 'completed' or ((status in ('canceled', 'interrupted') \
         or (status = 'failed' and json_type(result_json, '$.resumeCheckpointStep') = 'integer' \
             and json_extract(result_json, '$.resumeCheckpointStep') > 0)) \
         and not exists (select 1 from jobs as retry where retry.source_job_id = jobs.id)))";

fn mint_import_claim_capability(
    payload: &mut serde_json::Map<String, Value>,
) -> JobsStoreResult<()> {
    let secret = random_hex(32)
        .map_err(|error| JobsStoreError::Io(std::io::Error::other(error.to_string())))?;
    payload.insert(
        IMPORT_CLAIM_CAPABILITY_KEY.to_owned(),
        Value::String(secret),
    );
    Ok(())
}

fn execution_binding_sha256(
    job: &JobSnapshot,
    assigned_gpu: &str,
    portable_binding: &Option<Value>,
    backend: &str,
    source_route: &Option<Value>,
) -> JobsStoreResult<String> {
    crate::execution_receipt::json_sha256(&serde_json::json!({
        "jobType": job.job_type.as_str(),
        "payload": &job.payload,
        "requestedGpu": &job.requested_gpu,
        "assignedGpu": assigned_gpu,
        "portableModelBinding": portable_binding,
        "acceptedBackend": backend,
        "acceptedSourceRoute": source_route,
        "modelProvenance": job.extra.get(crate::model_artifacts::provenance::MODEL_PROVENANCE_KEY),
    }))
    .map_err(Into::into)
}

mod maintenance;
mod result_items;
mod routing;
pub use maintenance::{CompactionPolicy, CompactionReport, WalCheckpoint};
pub(crate) use routing::catalog::video_route_facts;

pub use result_items::{
    JobResultItemWrite, JobResultItemsPage, JOB_RESULT_ITEMS_PAGE_BYTES,
    MAX_JOB_RESULT_ITEMS_PAGE_LIMIT, MAX_JOB_RESULT_ITEMS_PER_APPEND, MAX_JOB_RESULT_ITEM_BYTES,
};

// Re-export the moved routing/gating surface so the store's remaining SQL-coupled dispatch,
// the `super::*` test modules below, and external consumers keep resolving these names through
// `jobs_store::` unchanged (sc-8816 — a pure code move, no API change). The dispatch code uses
// the gaps/mlx/candle predicates directly; the catalog lists are exercised only by the
// `#[cfg(test)]` routing suites, so that glob is test-gated to stay warning-clean.
pub(crate) use routing::candle::*;
#[cfg(not(test))]
pub(crate) use routing::catalog::image_family_is_mlx_routed;
#[cfg(test)]
pub(crate) use routing::catalog::*;
// The video memory gate (`crate::video_request`, sc-18814) reads its per-family backend surface
// from the catalog in every build, not only under `cfg(test)`, so these two escape the test-gated
// glob above by name.
#[cfg(not(test))]
pub(crate) use routing::catalog::{
    video_model_has_candle_video_route, video_model_is_mlx_video_routed,
};
pub(crate) use routing::gaps::*;
pub(crate) use routing::mlx::*;

// External re-export surface: `apps/rust-api/src/lib.rs` and the integration test
// (`tests/jobs_store.rs`) import these already-public items from `jobs_store::` directly.
pub use routing::catalog::{
    candle_routed_image_models, checkpoint_plan_checkpoint_id,
    imported_control_intent_is_material_resolved, imported_control_intent_is_material_with_facts,
    imported_entry_honors_legacy_quant, imported_entry_installed_path,
    imported_entry_loadable_path, imported_entry_routes, imported_entry_source_codec,
    imported_image_model_lora_advertisement, imported_image_request_provider_eligible,
    imported_lossy_attention_capability, imported_pose_control_mode_is_supported_resolved,
    imported_provider_routes, imported_video_adapter_surface_claimable,
    imported_video_lane_claims_with_lora, imported_video_model_candle_support,
    imported_video_model_mac_support, is_builtin_image_model, mac_capabilities,
    model_candle_support, model_mac_support, training_kernel_is_candle_routed,
    video_job_type_for_mode, ImportedProviderSurface, MacCapabilities, ModelCandleSupport,
    MAC_NOT_AVAILABLE_LABEL, MLX_ROUTED_TRAINING_KERNELS,
};
#[cfg(test)]
pub use routing::catalog::{
    imported_control_intent_is_material, imported_pose_control_mode_is_supported,
};
pub use routing::gaps::{
    candle_supported, convert_artifact_required_here, mac_rust_supported,
    video_request_is_claimable_by_any_lane, video_request_is_claimable_on_platform,
    UnsupportedReason, CANDLE_NATIVE_CONVERTERS, NATIVE_CONVERTERS,
};
pub use routing::route_coverage::generation_route_coverage;
// The explicit target -> backend-local trainer identity contract; the training catalog derives each
// target's x0 decoder (`limits.x0Decoder`) through it (epic 2123).
pub use routing::{
    canonical_video_route_probe, is_qwen_image_2_1_model, native_route_claims_request,
    native_route_claims_request_resolved, qwen_image_2_1_reference_ids,
    video_backend_mode_supported, video_mode_conditioning_requirements, video_ui_modes,
    QWEN_IMAGE_2_1_MODEL_IDS,
};

pub const ACTIVE_STATUSES: &[&str] = &JobStatus::active_statuses();

const PROGRESS_SIDE_EFFECT_RETRY_BASE_SECONDS: i64 = 5;
const PROGRESS_SIDE_EFFECT_RETRY_MAX_SECONDS: i64 = 5 * 60;
pub const TERMINAL_STATUSES: &[&str] = &JobStatus::terminal_statuses();

const MOTION_FRAME_OWNER_SQL: &str = "case when type = 'prompt_refine' and json_valid(payload_json)
    then json_extract(payload_json, '$.task') is :motion_frame_task
    and json_type(payload_json, '$.catalogVideoCaption') is 'object'
    and json_type(payload_json, '$.imagePaths') is 'array' else 0 end";
/// Pending (accepted-but-not-yet-worker-owned) statuses: a job in one of these is
/// waiting in the queue with no worker to acknowledge a cancel, so it can be
/// terminated immediately. These are the statuses the `cancel_job` fast path — and
/// the bulk [`JobsStore::cancel_pending_jobs`] — flip straight to terminal `canceled`.
/// Kept in lockstep with that fast-path branch and the web `pendingStatuses` set.
pub const PENDING_STATUSES: &[&str] = &JobStatus::pending_statuses();
/// Ceiling on one jobs listing: `JobsStore::list_jobs` and
/// `JobsStore::list_jobs_recently_updated` both clamp their caller's `limit` to this.
///
/// `GET /api/v1/jobs` takes no offset (and the SSE reconnect snapshot has no paging
/// either), so a listing is a whole page — this clamp is the only bound on how many
/// full job snapshots a single read will materialize, deserialize and ship. 1000 is
/// the shared depth of every queue surface (the API's default page, the reconnect
/// snapshot and the web client's retained-terminal cap) so a fresh load, a reconnect
/// and a long-lived Queue screen all see the same history.
pub const MAX_LISTED_JOBS: u32 = 1000;
pub const JOB_STATUSES: &[&str] = JobStatus::known_values();
pub const NON_GPU_JOB_TYPES: &[&str] = &[
    "model_download",
    "model_import",
    "model_convert",
    "lora_import",
    "lora_download",
    "dataset_parquet_import",
    "image_ai_analysis",
    "ref_mod_import",
];
pub const MAX_JOB_ATTEMPTS: u32 = 5;

/// The non-GPU job types as a quoted SQL list for `type in (...)` / `type not in
/// (...)` dispatch filters, derived once from [`NON_GPU_JOB_TYPES`]. This keeps
/// the SQL from drifting away from the declared contract — the drift this fixes
/// was `model_convert` living in the const but missing from the hard-coded SQL
/// lists (sc-1629). Values are crate constants, never user input, so direct
/// interpolation is safe.
fn non_gpu_job_types_sql() -> &'static str {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| {
        NON_GPU_JOB_TYPES
            .iter()
            .map(|job_type| format!("'{job_type}'"))
            .collect::<Vec<_>>()
            .join(", ")
    })
}

/// The only queued job types whose platform reachability is decided by the
/// off-Mac Candle eligibility projection. Keep this shared SQL list with the
/// reachability sweep's index and query so a new video type cannot silently
/// fall outside either half.
fn platform_reachability_video_job_types_sql() -> &'static str {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| {
        [
            "video_generate",
            "person_replace",
            "video_extend",
            "video_bridge",
        ]
        .iter()
        .map(|job_type| format!("'{job_type}'"))
        .collect::<Vec<_>>()
        .join(", ")
    })
}

/// Covering partial index over the queued claim header.
///
/// Every column the claim scan and its stale-facts probe read lives in this index, so those
/// scans never open the `jobs` b-tree. That matters on SQLite: the routing columns were added
/// by `ALTER TABLE` after `payload_json` / `result_json`, and reading a later column walks the
/// row's whole overflow chain, so a scan of the table itself pulled every queued job's full
/// record (~6.9 MB for 129 queued image edits) on each idle-worker poll. Rename the index when
/// its column list changes: `create index if not exists` keeps an older definition in place.
const CLAIM_HEADER_INDEX: &str = "idx_jobs_queued_claim_header_v1";

fn claim_header_index_sql() -> String {
    format!(
        "
        create index if not exists {CLAIM_HEADER_INDEX}
          on jobs(queue_rank desc, created_at, type, requested_gpu,
                  claim_facts_version, claim_payload_revision, payload_revision,
                  claim_mlx_eligible, claim_candle_eligible, claim_candle_pose_reject,
                  claim_training_mlx_only, claim_seedvr2_upscale,
                  claim_required_capability, claim_real_training, claim_requires_nvfp4,
                  claim_model_key_1, claim_model_key_2, claim_model_key_3,
                  claim_model_key_4, id)
         where status = 'queued';
        "
    )
}

/// The projection that keeps `job_claim_routes` in step with a `jobs` row named `row`.
///
/// A route row exists exactly while its job is queued and carries a portable binding or an
/// exact-replay expectation; every other queued job is unbound and replay-free, so it needs no
/// row. `route_keys_json` is the JSON array of the binding's `$.routes` keys (NULL when the job
/// has no binding), which is what the claim scan matches the worker's `backend:platform` against.
/// A binding or replay record that is not valid JSON projects as unclaimable rather than
/// failing the write or the startup rebuild.
fn job_claim_routes_insert_sql(row: &str, from: &str) -> String {
    format!(
        "
        insert into job_claim_routes (job_id, route_keys_json, exact_replay, replay_worker_id)
        select {row}.id,
               case when {row}.portable_model_binding_json is null then null
                    when json_valid({row}.portable_model_binding_json) then
                      (select json_group_array(key)
                         from json_each({row}.portable_model_binding_json, '$.routes'))
                    else '[]' end,
               {row}.exact_replay_expected_json is not null,
               case when json_valid({row}.exact_replay_expected_json)
                    then json_extract({row}.exact_replay_expected_json, '$.workerId') end
          {from}
         where {row}.status = 'queued'
           and ({row}.portable_model_binding_json is not null
                or {row}.exact_replay_expected_json is not null)
        "
    )
}

/// Narrow side table for the claim scan's portable-route and exact-replay filters, maintained by
/// triggers on every write path (enqueue, rebind, replay arming, requeue, claim, terminal,
/// delete, and out-of-band SQL alike) and rebuilt at startup.
///
/// The side table, not extra `jobs` columns, because a trigger that updated `jobs` would bump
/// `revision` a second time through `jobs_revision_after_update`.
fn job_claim_routes_schema_sql() -> String {
    let insert_new = job_claim_routes_insert_sql("new", "");
    format!(
        "
        create table if not exists job_claim_routes (
          job_id text primary key,
          route_keys_json text,
          exact_replay integer not null,
          replay_worker_id
        ) without rowid;
        drop trigger if exists jobs_claim_routes_after_insert;
        create trigger jobs_claim_routes_after_insert
        after insert on jobs
        begin
          delete from job_claim_routes where job_id = new.id;
          {insert_new};
        end;
        drop trigger if exists jobs_claim_routes_after_update;
        create trigger jobs_claim_routes_after_update
        after update of id, status, portable_model_binding_json, exact_replay_expected_json
        on jobs
        when old.status = 'queued' or new.status = 'queued'
        begin
          delete from job_claim_routes where job_id = old.id;
          {insert_new};
        end;
        drop trigger if exists jobs_claim_routes_after_delete;
        create trigger jobs_claim_routes_after_delete
        after delete on jobs
        when old.status = 'queued'
        begin
          delete from job_claim_routes where job_id = old.id;
        end;
        delete from job_claim_routes;
        {rebuild};
        ",
        rebuild = job_claim_routes_insert_sql("jobs", "from jobs"),
    )
}

/// The claim transaction's guard for queued rows whose persisted routing header is stale.
/// Served entirely by [`CLAIM_HEADER_INDEX`].
fn stale_claim_facts_probe_sql() -> &'static str {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| {
        format!(
            "select id, claim_facts_version, payload_revision, claim_payload_revision
               from jobs indexed by {CLAIM_HEADER_INDEX}
              where status = 'queued'
                and (claim_facts_version != ?1
                     or claim_payload_revision != payload_revision)
              order by queue_rank desc, created_at asc, rowid asc
              limit 1"
        )
    })
}

/// The claim candidate scan. It reads only [`CLAIM_HEADER_INDEX`] and `job_claim_routes`, never
/// a queued job's record, so an idle worker polling behind any number of jobs it cannot run pays
/// for their compact headers alone. `indexed by` makes a plan that cannot use the covering index
/// a prepare-time error instead of a silent full-record scan.
///
/// Parameters: ?1 worker GPU id, ?2 has-active-GPU-job flag, ?3 claim-facts version, ?4 the
/// worker's portable `backend:platform` route key (NULL when it has none), ?5 worker id, ?6
/// authenticated-for-dynamic-source flag, ?7 API-local proof flag.
fn claim_candidates_sql() -> &'static str {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| {
        format!(
            "
            select jobs.id, jobs.type, jobs.queue_rank, jobs.requested_gpu,
                   jobs.claim_mlx_eligible, jobs.claim_candle_eligible,
                   jobs.claim_candle_pose_reject, jobs.claim_training_mlx_only,
                   jobs.claim_seedvr2_upscale, jobs.claim_required_capability,
                   jobs.claim_real_training, jobs.claim_requires_nvfp4,
                   jobs.claim_model_key_1, jobs.claim_model_key_2,
                   jobs.claim_model_key_3, jobs.claim_model_key_4
              from jobs indexed by {CLAIM_HEADER_INDEX}
              left join job_claim_routes as routes on routes.job_id = jobs.id
             where jobs.status = 'queued'
               and (jobs.type != 'image_ai_analysis' or ?7 = 1)
               and (coalesce(routes.exact_replay, 0) = 0
                    or (routes.replay_worker_id = ?5 and ?6 = 1))
               and (routes.route_keys_json is null or
                    (?4 is not null and exists (
                        select 1 from json_each(routes.route_keys_json) where value = ?4)))
               and (jobs.type in ({list}) or jobs.requested_gpu = 'auto'
                    or jobs.requested_gpu = ?1)
               and (?2 = 0 or jobs.type in ({list}))
               and jobs.claim_facts_version = ?3
               and jobs.claim_payload_revision = jobs.payload_revision
             order by jobs.queue_rank desc, jobs.created_at asc, jobs.rowid asc
            ",
            list = non_gpu_job_types_sql()
        )
    })
}

fn queued_jobs_exist(connection: &Connection) -> JobsStoreResult<bool> {
    Ok(connection
        .prepare_cached("select exists(select 1 from jobs where status = 'queued')")?
        .query_row([], |row| row.get(0))?)
}

fn old_queued_jobs_exist(connection: &Connection, cutoff: &str) -> JobsStoreResult<bool> {
    Ok(connection
        .prepare_cached(
            "select exists(select 1 from jobs where status = 'queued' and created_at < ?1)",
        )?
        .query_row(params![cutoff], |row| row.get(0))?)
}

fn live_mlx_worker_exists(connection: &Connection, cutoff: &str) -> JobsStoreResult<bool> {
    Ok(connection
        .prepare_cached("select exists(select 1 from workers where gpu_id = 'mlx' and status != 'offline' and last_seen_at >= ?1)")?
        .query_row(params![cutoff], |row| row.get(0))?)
}

fn live_candle_worker_exists(connection: &Connection, cutoff: &str) -> JobsStoreResult<bool> {
    let mut statement = connection.prepare_cached(
        "select capabilities_json from workers where status != 'offline' and last_seen_at >= ?1",
    )?;
    let capabilities = statement.query_map(params![cutoff], |row| row.get::<_, String>(0))?;
    for encoded in capabilities {
        if encoded_worker_has_capability(&encoded?, "candle") {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The sole queued-to-failed sweep transition. Callers own eligibility, grace
/// windows and diagnostics; this helper owns guarded writes and affected IDs.
fn fail_queued_jobs(
    transaction: &Transaction<'_>,
    now: &str,
    candidates: impl IntoIterator<Item = (String, &'static str, String)>,
) -> JobsStoreResult<Vec<String>> {
    let mut failed_ids = Vec::new();
    for (id, message, error) in candidates {
        let changed = transaction.execute(
            "update jobs set status = 'failed', stage = 'failed', message = ?4,
                error = ?2, completed_at = ?1, updated_at = ?1, worker_id = null
              where id = ?3 and status = 'queued'",
            params![now, error, id, message],
        )?;
        if changed != 0 {
            failed_ids.push(id);
        }
    }
    Ok(failed_ids)
}

fn status_sql_list(statuses: &[&str]) -> String {
    statuses
        .iter()
        .map(|status| format!("'{}'", status.replace('\'', "''")))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The active (non-terminal, non-queued) statuses as a quoted SQL list for
/// `status in (...)` stale-sweep / claim-guard filters, derived once from
/// [`ACTIVE_STATUSES`] — same anti-drift rationale as [`non_gpu_job_types_sql`]
/// (sc-4207 / F-CORE-3): the list was copy-pasted into five SQL statements, so
/// adding/renaming an active status risked missing one. Values are crate
/// constants, never user input, so direct interpolation is safe.
fn active_statuses_sql() -> &'static str {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| status_sql_list(ACTIVE_STATUSES))
}

/// The terminal statuses as a quoted SQL list for `status not in (...)` filters,
/// derived once from [`TERMINAL_STATUSES`] — same anti-drift rationale as
/// [`active_statuses_sql`]. Used to select the non-terminal (still in-flight,
/// including `queued`) jobs for the queue summary. Values are crate constants,
/// never user input, so direct interpolation is safe.
fn terminal_statuses_sql() -> &'static str {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| status_sql_list(TERMINAL_STATUSES))
}

/// Rows still shown in the operator's queue (not soft-hidden by "Clear completed").
/// Shared verbatim by `idx_jobs_uncleared_status` and `queue_summary`'s count query:
/// SQLite only picks a partial index whose WHERE term the query repeats.
const UNCLEARED_JOBS_SQL: &str = "cleared_at is null";

/// Non-terminal rows (including `queued`). Shared verbatim by
/// `idx_jobs_unfinished_created` and `queue_summary`'s active-jobs query, for the
/// same partial-index reason as [`UNCLEARED_JOBS_SQL`]. `not in` (rather than a
/// list of the live statuses) keeps an unexpected status visible as active.
fn unfinished_jobs_sql() -> &'static str {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| format!("status not in ({})", terminal_statuses_sql()))
}

/// `list_jobs`'s query, with its optional project and status filters bound in that order
/// before the limit. Served by `idx_jobs_uncleared_project_created` with a project and
/// `idx_jobs_uncleared_created` without one: each holds only uncleared rows, already in
/// `created_at` order, so the limit stops the walk. A cleared job (sc-12231, issue #1556) is
/// soft-hidden from every queue list surface (the operator asked for it gone, so it never comes
/// back via a status filter either); the row still exists for Generation Stats.
fn list_jobs_sql(by_project: bool, by_status: bool) -> String {
    let mut sql = format!("select * from jobs where {UNCLEARED_JOBS_SQL}");
    if by_project {
        sql.push_str(" and project_id = ?");
    }
    if by_status {
        sql.push_str(" and status = ?");
    }
    sql.push_str(" order by created_at desc limit ?");
    sql
}

/// The SSE reconnect snapshot; walks `idx_jobs_uncleared_updated` newest first.
const RECENTLY_UPDATED_JOBS_SQL: &str = "select * from jobs
  where cleared_at is null
  order by updated_at desc, id desc
  limit ?1";

/// A project's saved LoRA runs (`?1`), a page at a time; searched through
/// `idx_jobs_project_type_created` by the `type` term of [`SAVED_LORA_RUN_SQL`].
fn saved_lora_runs_sql() -> String {
    format!(
        "select * from jobs where project_id = ?1 and ({SAVED_LORA_RUN_SQL})          order by completed_at desc, rowid desc limit ?2 offset ?3"
    )
}

/// A dataset's batch describe jobs, newest first; searched through
/// `idx_jobs_project_type_created`. `unfinished` keeps only non-terminal jobs.
fn dataset_batch_describe_jobs_sql(unfinished: bool) -> String {
    let status_filter = if unfinished {
        format!("and status not in ({})", terminal_statuses_sql())
    } else {
        String::new()
    };
    format!(
        "select * from jobs
          where type = ?1
            and project_id = ?2
            and json_extract(payload_json, '$.datasetId') = ?3
            {status_filter}
          order by created_at desc, rowid desc
          limit ?4 offset ?5"
    )
}

/// The rows "Cancel pending" ends, optionally for one project (bound as the last `?`).
///
/// `+project_id` keeps the planner off the project indexes here and in
/// [`uncleared_terminal_jobs_filter_sql`]: nearly every row of a typical queue belongs to the one
/// open project, so searching by it reads the whole queue and its JSON overflow pages, while the
/// status filter narrows straight to the few rows these touch.
fn pending_jobs_filter_sql(by_project: bool) -> String {
    let mut sql = format!("status in ({})", pending_statuses_sql());
    if by_project {
        sql.push_str(" and +project_id = ?");
    }
    sql
}

/// The rows "Clear completed" hides, optionally for one project (bound as the last `?`).
fn uncleared_terminal_jobs_filter_sql(by_project: bool) -> String {
    let mut sql = format!(
        "status in ({}) and {UNCLEARED_JOBS_SQL}",
        terminal_statuses_sql()
    );
    if by_project {
        sql.push_str(" and +project_id = ?");
    }
    sql
}

/// `queue_summary`'s per-status count query; served by `idx_jobs_uncleared_status`.
fn queue_summary_counts_sql() -> &'static str {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| {
        format!("select status, count(*) from jobs where {UNCLEARED_JOBS_SQL} group by status")
    })
}

/// `queue_summary`'s active-jobs query; served by `idx_jobs_unfinished_created`.
fn queue_summary_active_jobs_sql() -> &'static str {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| {
        format!(
            "select * from jobs where {} order by created_at desc",
            unfinished_jobs_sql()
        )
    })
}

/// The pending statuses as a quoted SQL list for `status in (...)` filters, derived
/// once from [`PENDING_STATUSES`] — same anti-drift rationale as
/// [`terminal_statuses_sql`]. Used to select the not-yet-started jobs the bulk
/// [`JobsStore::cancel_pending_jobs`] terminates. Values are crate constants, never
/// user input, so direct interpolation is safe.
fn pending_statuses_sql() -> &'static str {
    static SQL: OnceLock<String> = OnceLock::new();
    SQL.get_or_init(|| status_sql_list(PENDING_STATUSES))
}
const DISPATCH_MEMORY_NOT_WORSE_TOLERANCE_MB: f64 = 512.0;
const DISPATCH_MEMORY_RELIEF_THRESHOLD_MB: f64 = 1024.0;
const DISPATCH_LOW_MEMORY_THRESHOLD_MB: f64 = 2048.0;
const DISPATCH_HEALTHY_MEMORY_THRESHOLD_MB: f64 = 4096.0;
const DISPATCH_LOAD_NOT_WORSE_TOLERANCE_PERCENT: f64 = 10.0;
const DISPATCH_LOAD_RELIEF_THRESHOLD_PERCENT: f64 = 15.0;
const DISPATCH_HIGH_LOAD_THRESHOLD_PERCENT: f64 = 85.0;
const DISPATCH_RECOVERED_LOAD_THRESHOLD_PERCENT: f64 = 75.0;
const DISPATCH_MEMORY_USAGE_NOT_WORSE_TOLERANCE_PERCENT: f64 = 10.0;
const DISPATCH_MEMORY_USAGE_RELIEF_THRESHOLD_PERCENT: f64 = 10.0;
const DISPATCH_HIGH_MEMORY_USAGE_THRESHOLD_PERCENT: f64 = 90.0;
const DISPATCH_RECOVERED_MEMORY_USAGE_THRESHOLD_PERCENT: f64 = 80.0;

pub type JobsStoreResult<T> = Result<T, JobsStoreError>;

/// The API authenticates these independently for each claim. Registration metadata alone
/// never conveys authority to open private files staged by the API.
#[derive(Clone, Copy, Default)]
pub struct WorkerClaimProofs {
    pub dynamic_source: bool,
    pub api_local: bool,
}

#[derive(Debug)]
pub enum JobsStoreError {
    Io(std::io::Error),
    Sqlite(rusqlite::Error),
    Json(serde_json::Error),
    NotFound(String),
    InvalidStatus(String),
    InvalidNumber(String),
    InvalidRequestedGpu(String),
    RetiredModel(crate::request_validation::ValidationRefusal),
    RetryLimit {
        max_attempts: u32,
    },
    /// A progress report tried to change a job that already reached a terminal
    /// status. Terminal jobs are immutable; only an idempotent re-report of the
    /// same terminal status succeeds (sc-4172).
    TerminalJobImmutable {
        job_id: String,
        status: String,
    },
    /// A progress report came from a worker that no longer owns the job — the
    /// job was swept/canceled (worker_id cleared) or reclaimed. The worker
    /// should abandon the job (sc-4172).
    NotJobOwner {
        job_id: String,
    },
    /// A progress or terminal commit came from an attempt that was superseded by
    /// a newer claim, stale sweep, or user cancellation (`SW-7059` / APP-5 / §4.4).
    AttemptSuperseded {
        job_id: String,
        attempt_id: Option<String>,
        reason: String,
    },
    /// A terminal redelivery reused a committed `(attempt_id, finalization_key)`
    /// with a conflicting status, ordered artifact list, or execution receipt.
    ConflictingFinalization {
        job_id: String,
        attempt_id: String,
        finalization_key: String,
        detail: String,
    },
    /// A queued row was written without refreshing its versioned compact claim
    /// projection. Failing the claim visibly is safer than silently skipping or
    /// routing from stale payload-derived policy.
    StaleClaimRoutingFacts {
        job_id: String,
        stored_version: i64,
        expected_version: i64,
        payload_revision: i64,
        facts_payload_revision: i64,
    },
    /// The persisted projection advertises the current version but no longer
    /// matches the selected row's payload, indicating an out-of-band SQL edit
    /// or storage corruption. The row must not be claimed.
    ClaimRoutingFactsMismatch {
        job_id: String,
        version: i64,
    },
    /// `create_job` was asked to create a job in a status other than the legal pre-worker
    /// statuses ([`PENDING_STATUSES`]), e.g. a mid-lifecycle or terminal status. A programmer
    /// error, not user input.
    InvalidInitialStatus(String),
    /// A job result item a worker tried to store is malformed or over its size limit (SW-7082).
    InvalidResultItem(String),
    ReplayUnavailable(crate::execution_receipt::ReplayUnavailable),
    /// A heartbeat omitted its portable source claims for a worker row whose claims were dropped
    /// when it went offline. The worker must republish its full claim inventory; the API maps this
    /// to `PORTABLE_SOURCE_CLAIMS_REQUIRED_CODE`, which the worker answers in the same heartbeat.
    PortableSourceClaimsRequired {
        worker_id: String,
    },
}

/// Permit the existing retry freshness control while keeping the authorized source immutable.
pub fn download_binding_matches_payload(
    binding: &Value,
    payload: &serde_json::Map<String, Value>,
) -> bool {
    let Some(saved) = binding.get("payload").and_then(Value::as_object) else {
        return false;
    };
    let mut saved = saved.clone();
    let mut candidate = payload.clone();
    saved.remove("downloadAction");
    candidate.remove("downloadAction");
    saved == candidate
}

impl std::fmt::Display for JobsStoreError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "{error}"),
            Self::Sqlite(error) => write!(formatter, "{error}"),
            Self::Json(error) => write!(formatter, "{error}"),
            Self::NotFound(id) => write!(formatter, "Record not found: {id}"),
            Self::InvalidStatus(status) => write!(formatter, "Unsupported job status: {status}"),
            Self::InvalidNumber(field) => write!(formatter, "Invalid numeric value for {field}"),
            Self::InvalidRequestedGpu(detail) => write!(formatter, "{detail}"),
            Self::RetryLimit { max_attempts } => {
                write!(
                    formatter,
                    "Job retry limit reached after {max_attempts} attempts."
                )
            }
            Self::TerminalJobImmutable { job_id, status } => {
                write!(
                    formatter,
                    "Job {job_id} is already {status}; terminal jobs cannot be updated."
                )
            }
            Self::NotJobOwner { job_id } => {
                write!(
                    formatter,
                    "Progress rejected: the reporting worker no longer owns job {job_id}."
                )
            }
            Self::AttemptSuperseded {
                job_id,
                attempt_id,
                reason,
            } => match attempt_id {
                Some(attempt_id) => write!(
                    formatter,
                    "Progress rejected: attempt {attempt_id} for job {job_id} was superseded ({reason})."
                ),
                None => write!(
                    formatter,
                    "Progress rejected: attempt for job {job_id} was superseded ({reason})."
                ),
            },
            Self::ConflictingFinalization {
                job_id,
                attempt_id,
                finalization_key,
                detail,
            } => write!(
                formatter,
                "Conflicting terminal redelivery for job {job_id} (attempt {attempt_id}, finalizationKey {finalization_key}): {detail}"
            ),
            Self::StaleClaimRoutingFacts {
                job_id,
                stored_version,
                expected_version,
                payload_revision,
                facts_payload_revision,
            } => write!(
                formatter,
                "Job {job_id} has stale claim routing facts (version {stored_version}, expected {expected_version}; payload revision {payload_revision}, projected revision {facts_payload_revision}). Reinitialize the jobs store before claiming work."
            ),
            Self::ClaimRoutingFactsMismatch { job_id, version } => write!(
                formatter,
                "Job {job_id} claim routing facts at version {version} do not match its payload. Reinitialize the jobs store before claiming work."
            ),
            Self::InvalidInitialStatus(status) => write!(
                formatter,
                "A job can only be created in 'queued', 'pending_caption', 'pending_workflow', or 'pending_verification' status, not '{status}'."
            ),
            Self::InvalidResultItem(detail) => write!(formatter, "{detail}"),
            Self::ReplayUnavailable(reason) => write!(formatter, "{}", reason.reason),
            Self::RetiredModel(reason) => write!(formatter, "{reason}"),
            Self::PortableSourceClaimsRequired { worker_id } => write!(
                formatter,
                "Worker {worker_id} must republish its source claims: they were dropped when it went offline."
            ),
        }
    }
}

impl std::error::Error for JobsStoreError {}

impl JobsStoreError {
    /// Machine-readable SQLite lock classification for the API/worker retry seam. Do not make
    /// callers parse rusqlite's rendered wording: SQLite exposes both BUSY and LOCKED as stable
    /// result codes, while their human messages are not an API contract.
    pub fn is_database_locked(&self) -> bool {
        matches!(
            self,
            Self::Sqlite(error)
                if matches!(
                    error.sqlite_error_code(),
                    Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked)
                )
        )
    }
}

impl From<std::io::Error> for JobsStoreError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<rusqlite::Error> for JobsStoreError {
    fn from(error: rusqlite::Error) -> Self {
        Self::Sqlite(error)
    }
}

impl From<serde_json::Error> for JobsStoreError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

#[derive(Debug)]
pub struct JobsStore {
    db_path: PathBuf,
    /// Serializes writers AND owns the process's single long-lived write
    /// connection (sc-11202 / F-025). Every mutating method takes this mutex and
    /// reuses the connection inside it, so the hot claim/heartbeat/progress path
    /// no longer pays a fresh `Connection::open` + `create_dir_all` + WAL/
    /// busy_timeout/foreign_keys pragma round-trip per call. The connection is
    /// created lazily on first write (so `new` stays infallible) and its
    /// WAL/busy_timeout/foreign_keys pragmas are established exactly once when it
    /// opens. The mutex still serializes writers exactly as before, and because
    /// the connection lives entirely behind it, it is never touched by two
    /// threads at once. Read-only methods still open their own short-lived
    /// connection off the mutex and rely on WAL reader isolation (see
    /// `list_jobs`); the separate worker PROCESS keeps its own connection, so
    /// cross-process access and WAL semantics are unchanged.
    lock: Mutex<Option<Connection>>,
    /// Long-lived READ connection for no-op maintenance probes (worker liveness and queued
    /// candidates). These almost always find no work. Keep the probe off the writer mutex;
    /// actual state changes recheck their predicates in the write transaction.
    maintenance_probe: Mutex<Option<Connection>>,
    /// Deterministic, per-store evidence for the last claim's selection work.
    /// This is deliberately a count, rather than a duration: a large queue must
    /// not be able to turn a claim's JSON/snapshot work into an untestable timing
    /// assertion (sc-21620).
    last_claim_hydration: Mutex<ClaimHydrationStats>,
    /// Deterministic evidence that the platform-reachability sweep only
    /// hydrated rows its durable headers had already identified as candidates.
    last_platform_reachability_sweep: Mutex<PlatformReachabilitySweepStats>,
    /// Parsed private claim sets keyed by worker id, each with the `worker_claim_versions`
    /// token it was parsed under. A set is reused only while its token is unchanged.
    portable_claim_cache: Mutex<HashMap<String, (Vec<u8>, PortableClaimSet)>>,
    /// Deterministic evidence of how many claim sets were actually parsed (not served from
    /// `portable_claim_cache`); a count, like `last_claim_hydration`, not a duration.
    portable_claim_parses: std::sync::atomic::AtomicU64,
    /// When the owning API process started, as a stored-timestamp string. A stale worker whose
    /// last heartbeat predates it never reported to this process at all, so the stale sweep can
    /// say the app (or the machine) stopped mid-job instead of blaming a quiet worker. `None`
    /// keeps every stale job on the generic "lost contact" wording.
    session_started_at: Option<String>,
    /// How long each of this store's connections waits for a competing SQLite
    /// writer before failing `SQLITE_BUSY`. Production keeps the shared
    /// [`crate::store_util::SQLITE_BUSY_TIMEOUT`]; see [`Self::with_busy_timeout`].
    busy_timeout: std::time::Duration,
}

/// Selection work performed by the most recent claim on this store.
///
/// `candidate_rows_scanned` may grow with the queue: scanning lightweight SQL
/// headers is what lets a compatible job behind an incompatible prefix remain
/// visible. `routing_snapshots_hydrated` is the expensive part and must not
/// include rows rejected by their durable type/capability headers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClaimHydrationStats {
    pub candidate_rows_scanned: usize,
    pub routing_snapshots_hydrated: usize,
    pub claimed_snapshot_hydrated: usize,
}

/// Work performed by the most recent platform-reachability sweep.
///
/// The sweep may hydrate an unreachable video row to retain its existing
/// error grammar and event payload, but must never deserialize reachable or
/// non-video queued rows merely because a worker polled.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlatformReachabilitySweepStats {
    pub candidate_rows_scanned: usize,
    pub snapshots_hydrated: usize,
}

/// Version of the compact claim-routing projection persisted beside each job.
///
/// Bump this whenever [`ClaimRoutingFacts::from_job`] changes meaning. Startup
/// backfills every older row before workers can claim it, keeping policy changes
/// out of the latency-sensitive claim transaction.
// sc-26241: FLUX 3 exact package eligibility and publisher-tier device markers change both
// eligible flags and required_capability. Recompute persisted pre-tier facts at startup.
// SW-7102: version 4 adds `requires_nvfp4` (an NVFP4-frozen MiniMax-H3-Image expansion).
// SW-7190: version 5 routes by the top-level `variant` (bound over quantTier, mlxQuantize
// and convRot), so a persisted pre-variant projection must be recomputed.
// Version 7 gives LLM model/tier affinity its own key, including already queued requests.
// Version 8 requires explicit worker support for continuous video.
// Version 9 separates LTX native workflow jobs from older H3-aware workers.
// Version 10 requires native H3 continuity support for authored latent take jobs.
// Version 11 requires linked-sequence support for H3/LTX timeline exports.
const CLAIM_ROUTING_FACTS_VERSION: i64 = 11;

/// Payload-derived facts needed by worker compatibility and affinity scoring.
///
/// These are deliberately scalar and bounded. The source of truth remains the
/// existing routing predicates used by [`worker_supports_job`]; persistence only
/// prevents claim selection from decoding an unbounded number of payloads.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ClaimRoutingFacts {
    job_type: JobType,
    mlx_eligible: bool,
    candle_eligible: bool,
    candle_pose_reject: bool,
    training_mlx_only: bool,
    seedvr2_upscale: bool,
    required_capability: String,
    real_training: bool,
    /// The job additionally needs the NVFP4 device marker (an NVFP4-frozen prompt expansion).
    requires_nvfp4: bool,
    model_keys: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CreateJob {
    pub job_type: JobType,
    pub project_id: Option<String>,
    pub project_name: Option<String>,
    pub payload: Map<String, Value>,
    pub requested_gpu: String,
    pub source_job_id: Option<String>,
    pub duplicate_of_job_id: Option<String>,
    pub attempts: u32,
    /// Status the job is created in. `None` means the default `queued` (immediately
    /// claimable). `PendingCaption`, `PendingWorkflow` and `PendingVerification` are the
    /// API-owned, non-claimable pre-dispatch states. Any other value is rejected so a job cannot be born
    /// mid-lifecycle (for example `running`) or terminal.
    pub initial_status: Option<JobStatus>,
    /// Submit-time below-minimum memory warning (`SW-7417`, `E4`, `E5`), persisted atomically in
    /// the same SQLite transaction as the job insert (`memory_warning_json`, outside
    /// `payload_json`). Never overwrites an existing row on idempotent retry hit.
    pub memory_warning: Option<crate::admission::MemoryWarning>,
}

impl CreateJob {
    /// The initial status string for the insert, defaulting to `queued`. Enforces the
    /// invariant that a job is born only in a declared pre-worker state, so a caller cannot inject
    /// a mid-lifecycle or terminal status.
    fn initial_status_str(&self) -> JobsStoreResult<&'static str> {
        match &self.initial_status {
            None | Some(JobStatus::Queued) => Ok("queued"),
            Some(JobStatus::PendingCaption) => Ok("pending_caption"),
            Some(JobStatus::PendingWorkflow) => Ok("pending_workflow"),
            Some(JobStatus::PendingVerification) => Ok("pending_verification"),
            Some(other) => Err(JobsStoreError::InvalidInitialStatus(
                other.as_str().to_owned(),
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DuplicateJob {
    pub payload_changes: Map<String, Value>,
    pub requested_gpu: Option<String>,
}

/// The model-file admission a new job is created with: its verified binding (`None` for a
/// model-free job), or still verifying, with the status the job moves to once verified (SW-7527).
enum PortableAdmission<'a> {
    Bound(Option<&'a Value>),
    Verifying(JobStatus),
}

/// The portable source selected by canonical admission for a duplicate job.
pub struct DuplicatePortableBinding<'a> {
    pub binding: Option<&'a Value>,
    pub allow_rebind: bool,
    /// `None` (claimable) or `PendingVerification` while the API still verifies the model files
    /// the duplicate binds (SW-7527).
    pub initial_status: Option<JobStatus>,
}

/// Outcome of [`JobsStore::promote_pending_caption_job`] (sc-9120). `promoted` is `true` when the
/// job was still `pending_caption` and this call transitioned it to `queued`; `false` when the
/// guarded UPDATE matched nothing because the job had already left `pending_caption` (canceled by
/// the user, or recovered to `queued` on an API restart) — in which case the caller must NOT treat
/// the caption as having been applied. `job` is the row's current snapshot either way.
#[derive(Debug, Clone)]
pub struct PendingCaptionPromotion {
    pub promoted: bool,
    pub job: JobSnapshot,
}

/// Guarded transition result for an API-owned pending job (a composed workflow, or a job whose
/// model files are still being verified). `changed` is false when a concurrent cancel or terminal
/// transition won the race.
#[derive(Debug, Clone)]
pub struct PendingWorkflowTransition {
    pub changed: bool,
    pub job: JobSnapshot,
}

#[derive(Debug, Clone)]
pub struct RetryJob {
    pub payload_changes: Map<String, Value>,
}

#[derive(Debug, Clone)]
pub struct RegisterWorker {
    pub worker_id: String,
    pub gpu_id: String,
    pub gpu_name: Option<String>,
    pub capabilities: Vec<WorkerCapability>,
    pub loaded_models: Vec<String>,
    pub utilization: Option<WorkerUtilizationSnapshot>,
}

#[derive(Debug, Clone)]
pub struct WorkerHeartbeat {
    pub worker_id: String,
    pub status: WorkerStatus,
    pub current_job_id: Option<String>,
    pub loaded_models: Vec<String>,
    pub utilization: Option<WorkerUtilizationSnapshot>,
    /// Host-side remedy for a [`WorkerStatus::Unhealthy`] worker (sc-16260); `None` otherwise.
    pub status_reason: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ProgressUpdate {
    pub status: JobStatus,
    pub stage: ProgressStage,
    pub progress: f64,
    pub message: String,
    pub error: Option<String>,
    pub result: Option<Map<String, Value>>,
    pub eta_seconds: Option<f64>,
    /// Sampled GPU memory percentage observed by the worker at this progress
    /// point (0..100). The store keeps a running max across a job's progress
    /// updates (sc-2086) so completed-row meters render the peak.
    pub peak_gpu_memory_pct: Option<f64>,
    /// Sampled GPU load percentage observed at this progress point (0..100).
    /// Same running-max semantics as peak_gpu_memory_pct.
    pub peak_gpu_load_pct: Option<f64>,
    /// Runtime backend label the worker reports for this job
    /// ("mlx" / "mps" / "cuda" / "cpu"). First non-null value sticks — once a
    /// worker tells us which backend ran the job, subsequent status-only
    /// progress updates can't accidentally clear it. Drives the
    /// WorkerProgressCard arch pill.
    pub backend: Option<String>,
    /// Id of the worker reporting this progress. The store rejects the update
    /// unless this value and the job's `worker_id` are both present and match — a zombie worker
    /// whose job was swept to `interrupted` (worker_id cleared) or reclaimed by
    /// another worker can no longer resurrect or corrupt it (sc-4172). `None`
    /// is retained on the internal type so the wire contract can return the
    /// ownership 409 instead of failing JSON deserialization.
    pub worker_id: Option<String>,
}

/// Per-attempt ownership and idempotent finalization metadata carried by worker progress/terminal
/// reports (`SW-7059` / APP-5 / §4.4).
#[derive(Debug, Clone, Copy, Default)]
pub struct AttemptProgressBinding<'a> {
    pub attempt_id: Option<&'a str>,
    pub attempt_token: Option<&'a str>,
    pub finalization_key: Option<&'a str>,
}

#[derive(Debug, Clone)]
pub struct ProgressUpdateOutcome {
    pub job: JobSnapshot,
    pub previous_status: JobStatus,
    /// True only when this call won the ownership/terminal-state race and
    /// committed the supplied progress. Same-status terminal retries return
    /// the existing job with `applied == false`.
    pub applied: bool,
    /// A terminal progress report was accepted but its API-owned catalog /
    /// project side effects have not yet been durably folded into `result_json`.
    /// The owning worker may resume this idempotent work with a same-terminal
    /// retry; competing terminal reporters may not.
    pub side_effects_pending: bool,
    /// A terminal completion notification is durably queued behind promotion and
    /// `project.db` indexing (`SW-7059` / §4.4). The API must NOT emit a terminal
    /// `"job.updated"` event until side effects succeed and this outbox bit is
    /// atomically claimed (`1 -> 0`).
    pub completion_event_pending: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct StaleSweep {
    pub workers: Vec<WorkerSnapshot>,
    pub jobs: Vec<JobSnapshot>,
}

/// Outcome of [`JobsStore::heartbeat_worker`] (sc-18182).
///
/// The heartbeat can terminate a job as a side effect: an idle heartbeat from a
/// restarted worker orphans the job its previous incarnation was running. Callers
/// must be able to see that job, because an API caller has to publish `job.updated`
/// for it — the web client is SSE-driven and does not poll, so an unannounced
/// terminal transition leaves its progress bar frozen forever.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkerHeartbeatOutcome {
    /// The refreshed worker snapshot (this call's primary result).
    pub worker: WorkerSnapshot,
    /// The previously-active job this heartbeat marked `interrupted`, if any.
    pub interrupted_job: Option<JobSnapshot>,
}

fn matches_fixed_source_precision_upgrade(
    job_type: &JobType,
    payload: &crate::contracts::JsonObject,
    previous: Option<&Value>,
    next: Option<&Value>,
) -> bool {
    use crate::model_artifacts::portable_binding::PortableJobBinding;
    if !crate::source_precision::applies_to_job(job_type) {
        return false;
    }
    let (Some(previous), Some(next)) = (previous, next) else {
        return false;
    };
    let Some(entry) = payload.get("modelManifestEntry").and_then(Value::as_object) else {
        return false;
    };
    if crate::source_precision::SourcePrecision::for_entry(entry).is_none() {
        return false;
    }
    let Some(id) = entry.get("id").and_then(Value::as_str) else {
        return false;
    };
    serde_json::from_value::<PortableJobBinding>(previous.clone())
        .ok()
        .and_then(|binding| binding.with_fixed_source_precision(id).ok())
        .and_then(|binding| serde_json::to_value(binding).ok())
        .as_ref()
        == Some(next)
}

impl JobsStore {
    pub fn new(db_path: impl Into<PathBuf>) -> Self {
        Self {
            db_path: db_path.into(),
            lock: Mutex::new(None),
            maintenance_probe: Mutex::new(None),
            last_claim_hydration: Mutex::new(ClaimHydrationStats::default()),
            last_platform_reachability_sweep: Mutex::new(PlatformReachabilitySweepStats::default()),
            portable_claim_cache: Mutex::new(HashMap::new()),
            portable_claim_parses: std::sync::atomic::AtomicU64::new(0),
            session_started_at: None,
            busy_timeout: crate::store_util::SQLITE_BUSY_TIMEOUT,
        }
    }

    /// Override how long this store's connections wait for a competing writer
    /// (default `crate::store_util::SQLITE_BUSY_TIMEOUT`, 5 s). Production keeps
    /// the default. Cross-store contention tests take a longer wait: SQLite's busy
    /// handler polls rather than queueing, so on an oversubscribed host a waiter can
    /// lose the write lock to back-to-back writers for the whole 5 s and fail after
    /// waiting correctly (SW-7283). The wait never hides the SW-1054 regression: a
    /// DEFERRED read->write upgrade gets `SQLITE_BUSY` without the busy handler
    /// running, whatever this is set to.
    pub fn with_busy_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.busy_timeout = timeout;
        self
    }

    /// Record when the owning API process started (unix seconds), so the stale sweep can tell a
    /// job stranded by an app/machine stop apart from a worker that went quiet while the app ran.
    pub fn with_session_started_at(mut self, unix_seconds: i64) -> Self {
        self.session_started_at = Some(format_unix_seconds(unix_seconds));
        self
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Return deterministic instrumentation for the last call to
    /// [`Self::claim_next_job`] or [`Self::claim_next_job_routed`].
    pub fn last_claim_hydration(&self) -> ClaimHydrationStats {
        *self.last_claim_hydration.lock()
    }

    /// Return deterministic instrumentation for the most recent
    /// [`Self::fail_platform_unreachable_jobs`] call.
    pub fn last_platform_reachability_sweep(&self) -> PlatformReachabilitySweepStats {
        *self.last_platform_reachability_sweep.lock()
    }

    pub fn initialize(&self) -> JobsStoreResult<()> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        transaction.execute_batch(
            "
            create table if not exists jobs (
              id text primary key,
              type text not null,
              status text not null,
              queue_rank integer not null default 0,
              project_id text,
              project_name text,
              payload_json text not null,
              result_json text not null default '{}',
              requested_gpu text not null default 'auto',
              assigned_gpu text,
              worker_id text,
              progress real not null default 0,
              stage text not null default 'queued',
              message text not null default '',
              error text,
              eta_seconds real,
              attempts integer not null default 1,
              source_job_id text,
              duplicate_of_job_id text,
              cancel_requested integer not null default 0,
              created_at text not null,
              updated_at text not null,
              started_at text,
              completed_at text,
              canceled_at text,
              last_heartbeat_at text
            );

            create index if not exists idx_jobs_status_created
              on jobs(status, created_at);
            create index if not exists idx_jobs_project_created
              on jobs(project_id, created_at);
            create index if not exists idx_jobs_created
              on jobs(created_at);
            create index if not exists idx_jobs_assigned_gpu_status
              on jobs(assigned_gpu, status);
            create index if not exists idx_jobs_worker_status
              on jobs(worker_id, status);
            create index if not exists idx_jobs_source_job
              on jobs(source_job_id);

            create table if not exists workers (
              id text primary key,
              gpu_id text not null,
              gpu_name text,
              status text not null,
              current_job_id text,
              capabilities_json text not null,
              loaded_models_json text not null,
              utilization_json text,
              registered_at text not null,
              last_seen_at text not null
            );
            ",
        )?;
        ensure_column(&transaction, "workers", "utilization_json", "text")?;
        ensure_column(&transaction, "workers", "platform", "text")?;
        // Authenticated worker source proofs remain private; WorkerSnapshot never reads this.
        ensure_column(
            &transaction,
            "workers",
            "portable_source_claims_json",
            "text",
        )?;
        ensure_column(
            &transaction,
            "workers",
            "source_proof_authenticated",
            "integer not null default 0",
        )?;
        // A change token per worker claim set, so admission and claims can reuse a parsed set until
        // it changes instead of re-reading and re-parsing MBs of claim JSON per worker on every
        // submission or poll (`JobsStore::worker_claim_set`). Triggers on `worker_source_claims`
        // maintain it on every write path (register, heartbeat, offline, cleanup, deletes) without
        // each statement having to remember it. A heartbeat that re-sends the stored claims (or
        // omits them) leaves the token alone. The triggers upsert rather than `insert or replace`:
        // an outer statement's conflict policy (an UPSERT's ABORT) overrides a trigger's
        // `or replace`.
        //
        // The claim text itself lives in `worker_source_claims`, never in the `workers` row. SQLite
        // rewrites a whole record on any UPDATE, overflow pages included, so a multi-MB inventory in
        // the row made every heartbeat (and every `last_seen_at` or proof-flag write) read and
        // rewrite it under the store's write lock: ~8 MB per heartbeat. With both GPU workers loading
        // weights, the API spent its write lock on that churn while a finished job's terminal commit
        // waited behind it past the worker's 90s liveness window. The legacy `workers` column stays
        // (older databases have it) but is always NULL; startup moves any value it still holds.
        // Taking a worker offline drops its claims (a claim set only means something for a live
        // worker; see `JobsStoreError::PortableSourceClaimsRequired`).
        transaction.execute_batch(
            "
            create table if not exists worker_claim_versions (
              worker_id text primary key,
              token blob not null
            );
            insert or ignore into worker_claim_versions (worker_id, token)
              select id, randomblob(16) from workers;
            drop trigger if exists workers_claim_version_after_insert;
            create trigger workers_claim_version_after_insert
            after insert on workers
            begin
              insert into worker_claim_versions (worker_id, token)
                values (new.id, randomblob(16))
                on conflict(worker_id) do update set token = excluded.token;
            end;
            drop trigger if exists workers_claim_version_after_update;
            create table if not exists worker_source_claims (
              worker_id text primary key,
              claims_json text not null
            );
            drop trigger if exists worker_source_claims_version_after_insert;
            create trigger worker_source_claims_version_after_insert
            after insert on worker_source_claims
            begin
              insert into worker_claim_versions (worker_id, token)
                values (new.worker_id, randomblob(16))
                on conflict(worker_id) do update set token = excluded.token;
            end;
            drop trigger if exists worker_source_claims_version_after_update;
            create trigger worker_source_claims_version_after_update
            after update of claims_json on worker_source_claims
            when new.claims_json is not old.claims_json
            begin
              insert into worker_claim_versions (worker_id, token)
                values (new.worker_id, randomblob(16))
                on conflict(worker_id) do update set token = excluded.token;
            end;
            drop trigger if exists worker_source_claims_version_after_delete;
            create trigger worker_source_claims_version_after_delete
            after delete on worker_source_claims
            begin
              insert into worker_claim_versions (worker_id, token)
                values (old.worker_id, randomblob(16))
                on conflict(worker_id) do update set token = excluded.token;
            end;
            drop trigger if exists workers_offline_drops_source_claims;
            create trigger workers_offline_drops_source_claims
            after update of status on workers
            when new.status = 'offline'
            begin
              delete from worker_source_claims where worker_id = new.id;
            end;
            drop trigger if exists workers_claim_version_after_delete;
            create trigger workers_claim_version_after_delete
            after delete on workers
            begin
              delete from worker_source_claims where worker_id = old.id;
              delete from worker_claim_versions where worker_id = old.id;
            end;
            insert into worker_source_claims (worker_id, claims_json)
              select id, portable_source_claims_json from workers
               where typeof(portable_source_claims_json) != 'null'
              on conflict(worker_id) do update set claims_json = excluded.claims_json;
            update workers set portable_source_claims_json = null
             where typeof(portable_source_claims_json) != 'null';
            ",
        )?;
        // Unknown historical provenance is NULL, not a reconstruction from today's catalog.
        // Only the API's validated-plan handoff may freeze this write-once column.
        ensure_column(&transaction, "jobs", "model_provenance_json", "text")?;
        ensure_column(&transaction, "jobs", "download_binding_json", "text")?;
        // A portable source commitment is private claim authority, not public job metadata.
        ensure_column(&transaction, "jobs", "portable_model_binding_json", "text")?;
        // Execution receipts are private until a claim-bound terminal transaction accepts
        // them. Never add these fields to JobSnapshot or result_json.
        ensure_column(&transaction, "jobs", "execution_claim_capability", "text")?;
        ensure_column(
            &transaction,
            "jobs",
            "execution_claim_binding_sha256",
            "text",
        )?;
        ensure_column(&transaction, "jobs", "execution_claim_backend", "text")?;
        ensure_column(
            &transaction,
            "jobs",
            "execution_claim_source_route_json",
            "text",
        )?;
        ensure_column(&transaction, "jobs", "execution_receipt_json", "text")?;
        ensure_column(&transaction, "jobs", "exact_replay_expected_json", "text")?;
        ensure_column(&transaction, "jobs", "exact_replay_payload_sha256", "text")?;
        ensure_column(
            &transaction,
            "jobs",
            "historical_source_attempts",
            "integer not null default 0",
        )?;
        ensure_column(
            &transaction,
            "jobs",
            "historical_source_retry_after",
            "integer not null default 0",
        )?;
        // Durable worker-queue priority. Zero is the normal FIFO lane; positive ranks are
        // assigned monotonically whenever a job jumps to the front. Image Editor and language-model
        // jobs get a rank at creation, while the Queue screen can rank any still-pending jobs
        // explicitly. The claim query reads this column before its existing GPU-affinity
        // optimizations, so priority survives restarts and never preempts work already in flight.
        ensure_column(
            &transaction,
            "jobs",
            "queue_rank",
            "integer not null default 0",
        )?;
        transaction.execute_batch(
            "
            create index if not exists idx_jobs_status_queue_rank_created
              on jobs(status, queue_rank desc, created_at);
            ",
        )?;
        // sc-21620 review repair: keep payload-derived claim compatibility and
        // warm-model affinity in bounded scalar columns. The claim transaction
        // may scan any number of these lightweight headers, but it never has to
        // decode a same-type incompatible prefix or every compatible peer in a
        // rank. Versioning makes routing-policy changes an initialize-time
        // backfill instead of a hidden claim-time migration.
        for (column, definition) in [
            ("claim_facts_version", "integer not null default 0"),
            ("claim_payload_revision", "integer not null default 0"),
            ("claim_mlx_eligible", "integer not null default 0"),
            ("claim_candle_eligible", "integer not null default 0"),
            ("claim_candle_pose_reject", "integer not null default 0"),
            ("claim_training_mlx_only", "integer not null default 0"),
            ("claim_seedvr2_upscale", "integer not null default 0"),
            ("claim_required_capability", "text not null default ''"),
            ("claim_real_training", "integer not null default 0"),
            ("claim_requires_nvfp4", "integer not null default 0"),
            ("claim_model_key_1", "text"),
            ("claim_model_key_2", "text"),
            ("claim_model_key_3", "text"),
            ("claim_model_key_4", "text"),
        ] {
            ensure_column(&transaction, "jobs", column, definition)?;
        }
        // The reachability sweep runs before each claim. Restrict its lookup to
        // the only rows whose durable headers can identify them as unreachable,
        // rather than reading payload JSON from the entire queued table.
        transaction.execute_batch(&format!(
            "
            create index if not exists idx_jobs_queued_platform_unreachable_video
              on jobs(type, claim_facts_version, claim_candle_eligible)
             where status = 'queued'
               and type in ({})
               and claim_candle_eligible = 0;
            ",
            platform_reachability_video_job_types_sql()
        ))?;
        // sc-16260: why an `unhealthy` worker withdrew its capabilities — the host-side remedy,
        // so the Queue screen can explain a stalled queue instead of leaving an operator to read
        // container logs. Nullable and absent on every healthy worker.
        ensure_column(&transaction, "workers", "status_reason", "text")?;
        // sc-2086: per-job peak GPU memory % and load %, written by the worker
        // along with progress so a completed row shows the peak the run reached.
        ensure_column(&transaction, "jobs", "peak_gpu_memory_pct", "real")?;
        ensure_column(&transaction, "jobs", "peak_gpu_load_pct", "real")?;
        // Runtime backend label written by the worker ("mlx" / "mps" / "cuda" / "cpu"); `mps`
        // remains readable for historical rows. First-non-null wins so the WorkerProgressCard's
        // arch pill stays stable across the run.
        ensure_column(&transaction, "jobs", "backend", "text")?;
        // SW-7417: below-minimum memory warning (submit / claim / run), persisted outside
        // `payload_json` so it is never a request input and never stripped with payloads.
        ensure_column(&transaction, "jobs", "memory_warning_json", "text")?;
        // SW-7527: the status a job created while its model files were still being verified moves
        // to once they verify. Null on every other job, and cleared when the verified binding is
        // written, so a non-null value on a finished job means it never got its binding.
        ensure_column(&transaction, "jobs", "model_verification_next", "text")?;
        // SW-7527: a directory the request that created a still-verifying job made for it (a
        // training continuation's copied checkpoint), removed if the verification fails. Only the
        // creating request sets it, so a retry or replay never owns an earlier run's directory.
        ensure_column(
            &transaction,
            "jobs",
            "model_verification_owned_output",
            "text",
        )?;
        // Durable per-row ordering for SSE reconciliation. updated_at is
        // intentionally second-granularity, so it cannot distinguish two
        // commits in the same second. The trigger advances revision for every
        // UPDATE without requiring each mutation site to remember the field.
        ensure_column(
            &transaction,
            "jobs",
            "revision",
            "integer not null default 0",
        )?;
        // Separate payload revisioning makes out-of-band payload SQL visible to
        // the header path without reading or hashing payload_json during claim.
        ensure_column(
            &transaction,
            "jobs",
            "payload_revision",
            "integer not null default 0",
        )?;
        transaction.execute_batch(
            "
            drop trigger if exists jobs_revision_after_update;
            create trigger jobs_revision_after_update
            after update on jobs
            when new.revision = old.revision
            begin
              update jobs
                 set revision = old.revision + 1,
                     payload_revision =
                       case when new.payload_json != old.payload_json
                            then old.payload_revision + 1
                            else new.payload_revision end
               where id = new.id;
            end;
            ",
        )?;
        // The claim scan reads only this covering header index plus the narrow route table,
        // never a queued job's record (see `CLAIM_HEADER_INDEX`). Both need every column above.
        transaction.execute_batch(&claim_header_index_sql())?;
        transaction.execute_batch(&job_claim_routes_schema_sql())?;
        // Durable handoff between terminal progress acceptance and the API's
        // idempotent catalog/project writes. The bit is set in the same
        // transaction as terminal acceptance and cleared only by the guarded
        // result CAS after those writes succeed.
        ensure_column(
            &transaction,
            "jobs",
            "progress_side_effects_pending",
            "integer not null default 0",
        )?;
        // Persist retry scheduling with the handoff itself. Failed side effects
        // leave the due set until their backoff expires, preventing a fixed
        // oldest-first batch from hot-looping poison rows and starving newer
        // handoffs after an API restart.
        ensure_column(
            &transaction,
            "jobs",
            "progress_side_effects_retry_count",
            "integer not null default 0",
        )?;
        ensure_column(
            &transaction,
            "jobs",
            "progress_side_effects_retry_at",
            "integer not null default 0",
        )?;
        // SW-7059 (APP-5 / §4.4): unconditional per-claim attempt identity, private
        // attempt capability, idempotent terminal finalization metadata, and the
        // post-commit completion notification outbox bit. Never project `attempt_token`
        // into public JobSnapshot or SSE payloads.
        ensure_column(&transaction, "jobs", "attempt_id", "text")?;
        ensure_column(&transaction, "jobs", "attempt_token", "text")?;
        ensure_column(&transaction, "jobs", "finalization_key", "text")?;
        ensure_column(&transaction, "jobs", "committed_attempt_id", "text")?;
        ensure_column(&transaction, "jobs", "committed_artifact_ids_json", "text")?;
        ensure_column(&transaction, "jobs", "committed_result_sha256", "text")?;
        ensure_column(
            &transaction,
            "jobs",
            "completion_event_pending",
            "integer not null default 0",
        )?;
        transaction.execute_batch(&format!(
            "
            create index if not exists idx_jobs_pending_side_effect_retry
              on jobs(progress_side_effects_retry_at, updated_at, id)
             where progress_side_effects_pending = 1
               and status in ({terminal});
            create index if not exists idx_jobs_pending_completion_event_retry
              on jobs(progress_side_effects_retry_at, updated_at, id)
             where completion_event_pending = 1
               and status in ({terminal});
            ",
            terminal = terminal_statuses_sql(),
        ))?;
        // Soft-hide marker for the "Clear completed" queue action (sc-12231, issue #1556).
        // A cleared job is dropped from the operator's queue list + counts (see
        // `list_jobs` / `queue_summary`) but the row is deliberately kept: the
        // Generation Stats feed (epic 10402) inner-joins `generation_metrics` to
        // `jobs`, so deleting the row would silently wipe that run's stats and
        // orphan its metrics. Non-null == "cleared from the queue", timestamped.
        ensure_column(&transaction, "jobs", "cleared_at", "text")?;
        // Every queue publish runs `queue_summary`'s two scans. Both used to walk the whole
        // table (~22k rows, ~50-110 ms each on a real install) to find the handful of
        // uncleared or unfinished rows; these partial indexes hold only those rows. SQLite uses
        // a partial index only when the query repeats its WHERE term verbatim, so both sides
        // share `UNCLEARED_JOBS_SQL` / `unfinished_jobs_sql()`.
        transaction.execute_batch(&format!(
            "
            create index if not exists idx_jobs_uncleared_status
              on jobs(status)
             where {UNCLEARED_JOBS_SQL};
            create index if not exists idx_jobs_unfinished_created
              on jobs(created_at)
             where {unfinished};
            ",
            unfinished = unfinished_jobs_sql(),
        ))?;
        // `cleared_at`, `completed_at` and `type` sit after the ~19 KB payload/result JSON, so a
        // query that only ORDERS by an index and filters on them row by row walks every row's
        // overflow pages (~10 us a row). With most of a long-lived queue cleared, that made the
        // queue list (`list_jobs`, 90-130 ms), the SSE reconnect snapshot
        // (`list_jobs_recently_updated`, 74 ms), the Training Studio / batch-describe pages
        // (80-150 ms) and the startup retention purge (300+ ms per statement, deleting nothing)
        // scan the table. These indexes hold or lead with exactly the rows those queries want.
        transaction.execute_batch(&format!(
            "
            create index if not exists idx_jobs_uncleared_created
              on jobs(created_at)
             where {UNCLEARED_JOBS_SQL};
            create index if not exists idx_jobs_uncleared_project_created
              on jobs(project_id, created_at)
             where {UNCLEARED_JOBS_SQL};
            create index if not exists idx_jobs_uncleared_updated
              on jobs(updated_at, id)
             where {UNCLEARED_JOBS_SQL};
            create index if not exists idx_jobs_project_type_created
              on jobs(project_id, type, created_at);
            create index if not exists idx_jobs_terminal_completed
              on jobs(completed_at)
             where status in ({terminal});
            ",
            terminal = terminal_statuses_sql(),
        ))?;
        // Non-null == the user removed this run from Training Studio's saved runs
        // (`remove_saved_lora_run`). It is never listed or retained as saved work again.
        ensure_column(&transaction, "jobs", "history_removed_at", "text")?;
        // Structured per-run generation metrics (epic 10402). A companion table
        // keyed 1:1 by job id — kept out of the hot `jobs` row so the queue
        // read path stays lean. Written by the worker on completion and read
        // back by the Generation Stats views. Every settings/timing/hardware
        // column is nullable so any job type populates only what applies.
        transaction.execute_batch(
            "
            create table if not exists generation_metrics (
              job_id text primary key,
              model text,
              quant_label text,
              quant_bits integer,
              sampler text,
              scheduler text,
              scheduler_shift real,
              steps integer,
              image_count integer,
              guidance_scale real,
              true_cfg_scale real,
              guidance_method text,
              use_pid integer,
              pid_target text,
              width integer,
              height integer,
              seed integer,
              loras_json text,
              load_ms integer,
              sample_ms integer,
              decode_ms integer,
              total_ms integer,
              peak_memory_bytes integer,
              peak_memory_pct real,
              peak_gpu_load_pct real,
              backend text,
              updated_at text not null
            );

            create index if not exists idx_genmetrics_model
              on generation_metrics(model);
            create index if not exists idx_genmetrics_quant
              on generation_metrics(quant_label);
            ",
        )?;
        // Batch size per job (epic 10402, sc-10426) — added after the table shipped,
        // so back-fill the column on existing generation_metrics tables.
        ensure_column(&transaction, "generation_metrics", "image_count", "integer")?;
        // Source codec vs execution representation (sc-21484, epic 11037) — added after the table
        // shipped, so back-fill both columns on existing tables like `image_count` above.
        //
        // Two columns rather than one because they answer two different questions and historically
        // got collapsed into `quant_label`: `source_codec` is what the file STORES (device
        // independent — `"nvfp4-v1"` on every host) and `execution_representation` is what THIS run
        // materialized it as (`"native-packed"` / `"dense-fallback"`). Both stay null on every
        // historical row and on every run whose lane does not classify a source codec; a null
        // `execution_representation` means "not measured", never "dense".
        ensure_column(&transaction, "generation_metrics", "source_codec", "text")?;
        ensure_column(
            &transaction,
            "generation_metrics",
            "execution_representation",
            "text",
        )?;
        ensure_column(
            &transaction,
            "generation_metrics",
            "veda_execution_json",
            "text",
        )?;
        // SW-6132: the candle worker's per-job attention path receipt (`attentionExecution`).
        ensure_column(
            &transaction,
            "generation_metrics",
            "attention_execution_json",
            "text",
        )?;
        // Retention may remove the owning queue row, but Generation Stats is
        // historical product data rather than queue history. Materialize the
        // joined row before purging so aggregate charts remain complete.
        transaction.execute_batch(
            "
            create table if not exists generation_metrics_history as
              select m.*, j.type as j_type, j.status as j_status,
                     j.project_id as j_project_id, j.created_at as j_created_at
                from generation_metrics m join jobs j on j.id = m.job_id
               where 0;
            create unique index if not exists idx_genmetrics_history_job
              on generation_metrics_history(job_id);
            create index if not exists idx_genmetrics_history_created
              on generation_metrics_history(j_created_at);
            ",
        )?;
        // The history mirror is created `as select m.*, j.…` from `generation_metrics`, so a FRESH
        // database inherits every column added above. An EXISTING database does not — its history
        // table was materialized before those columns existed — so each new metrics column has to
        // be back-filled here as well (sc-21484).
        //
        // Back-filling is not enough on its own: `ensure_column` appends, so on an existing
        // database these two land AFTER the `j_*` identity columns while the source query produces
        // them BEFORE. The count still matches, so a positional `insert … select m.*, j.…` would
        // not error — it would silently write `j_type` into `source_codec`. That is why
        // `purge_terminal_jobs_completed_before` names every column on both sides instead of
        // relying on `*`; keep it that way.
        //
        // `image_count` is here for the same reason and was MISSED (sc-11045 review): it was
        // back-filled onto `generation_metrics` (epic 10402) but never onto the history mirror, so
        // a database materialized before epic 10402 has a history table without it — and both
        // pieces of named SQL below reference `image_count` on that table by name. Every retention
        // sweep and every Generation Stats read on such an install fails with "no such column"
        // rather than degrading. Naming the columns is what makes the mapping order-independent; it
        // is also what makes a MISSING column a hard error instead of a silent shift.
        ensure_column(
            &transaction,
            "generation_metrics_history",
            "image_count",
            "integer",
        )?;
        ensure_column(
            &transaction,
            "generation_metrics_history",
            "source_codec",
            "text",
        )?;
        ensure_column(
            &transaction,
            "generation_metrics_history",
            "execution_representation",
            "text",
        )?;
        ensure_column(
            &transaction,
            "generation_metrics_history",
            "veda_execution_json",
            "text",
        )?;
        ensure_column(
            &transaction,
            "generation_metrics_history",
            "attention_execution_json",
            "text",
        )?;
        // Per-item job results (SW-7082), kept out of the replaced-per-POST `result_json`.
        transaction.execute_batch(result_items::RESULT_ITEMS_SCHEMA)?;
        backfill_claim_routing_facts(&transaction)?;
        // Previously admitted, bound jobs also predate the live catalog. Fail these once at
        // startup so a removed route cannot leave old queued rows waiting for a worker forever.
        let queued = self.list_jobs_by_status_on_connection(&transaction, &["queued"])?;
        fail_queued_jobs(
            &transaction,
            &format_unix_seconds(now_unix_seconds()),
            queued.into_iter().filter_map(|job| {
                crate::request_validation::reject_retired_model_job(&job.job_type, &job.payload)
                    .err()
                    .map(|error| (job.id, "This model is no longer supported.", error.detail))
            }),
        )?;
        release_dead_worker_rows(&transaction, now_unix_seconds())?;
        transaction.commit()?;
        Ok(())
    }

    /// Remove terminal queue history older than `retention_days`.
    ///
    /// Zero disables retention. The cutoff is resolved to a fixed timestamp
    /// here, in Rust, rather than being left as a `datetime('now', ...)`
    /// modifier for SQLite to evaluate: `now` is constant only within a single
    /// `sqlite3_step`, so a modifier re-evaluated by each of the four statements
    /// below would let the cutoff ADVANCE mid-transaction. A job whose
    /// `completed_at` fell between two of those evaluations was then deleted
    /// from `jobs` and `generation_metrics` without ever being materialized
    /// into the history table — a silent, permanent loss of the run from
    /// Generation Stats, re-rolled on every API start (sc-17597).
    pub fn purge_terminal_jobs_older_than(&self, retention_days: u32) -> JobsStoreResult<usize> {
        self.purge_terminal_jobs_older_than_retaining_motion_frames(retention_days, Some(&[]))
    }

    /// Preserve only unresolved motion-caption frame owners. `None` indicates that startup could
    /// not read the ownership state, so known motion-caption jobs retain their receipts.
    pub fn purge_terminal_jobs_older_than_retaining_motion_frames(
        &self,
        retention_days: u32,
        pending_motion_jobs: Option<&[String]>,
    ) -> JobsStoreResult<usize> {
        if retention_days == 0 {
            return Ok(0);
        }
        let cutoff = format_unix_seconds(now_unix_seconds() - i64::from(retention_days) * 86_400);
        self.purge_terminal_jobs_completed_before_retaining_motion_frames(
            &cutoff,
            pending_motion_jobs,
        )
    }

    /// Remove terminal queue history completed strictly before `cutoff` (a
    /// `YYYY-MM-DDTHH:MM:SSZ` UTC timestamp, the shape [`utc_now`] emits).
    ///
    /// Job-owned metrics are materialized into the independent Generation Stats
    /// history and then deleted in the same immediate transaction as their
    /// owning jobs. Legacy orphan metrics are also removed. Every statement
    /// shares the one caller-supplied cutoff, so the window cannot move
    /// underneath the sweep; a job completed exactly ON the cutoff is retained.
    /// Saved LoRA runs (completed, or recoverable stopped runs not yet retried) are cleared
    /// from the queue at the cutoff, but retained for training history, continuation and resume.
    pub fn purge_terminal_jobs_completed_before(&self, cutoff: &str) -> JobsStoreResult<usize> {
        self.purge_terminal_jobs_completed_before_retaining_motion_frames(cutoff, Some(&[]))
    }

    fn purge_terminal_jobs_completed_before_retaining_motion_frames(
        &self,
        cutoff: &str,
        pending_motion_jobs: Option<&[String]>,
    ) -> JobsStoreResult<usize> {
        use crate::request_validation::utility_validation::VIDEO_MOTION_DESCRIBE_TASK;

        let pending = pending_motion_jobs.map(|job_ids| serde_json::json!(job_ids).to_string());
        let purge_params = params![cutoff, pending, VIDEO_MOTION_DESCRIBE_TASK];
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let terminal = terminal_statuses_sql();
        // Every `completed_at` is written by `utc_now` as `YYYY-MM-DDTHH:MM:SSZ`, which sorts as
        // text in time order, so the cutoff compares raw. Wrapping the column in `datetime()`
        // hid it from every index: each statement below walked all terminal rows (300+ ms each
        // at startup, purging nothing). `indexed by` pins the range search of the terminal
        // `completed_at` index, which the planner otherwise passes over for the status index.
        let predicate = format!(
            "status in ({terminal}) and completed_at is not null \
             and completed_at < ?1 \
             and coalesce(({SAVED_LORA_RUN_SQL}), 0) = 0 \
             and not (case when ?2 is null then {MOTION_FRAME_OWNER_SQL} \
                 else id in (select value from json_each(?2)) end)"
        );
        let purged_ids =
            format!("select id from jobs indexed by idx_jobs_terminal_completed where {predicate}");
        transaction.execute(
            &format!(
                "update jobs indexed by idx_jobs_terminal_completed \
                 set cleared_at = coalesce(cleared_at, ?2) \
                 where status in ({terminal}) and ({SAVED_LORA_RUN_SQL}) and cleared_at is null \
                 and completed_at is not null and completed_at < ?1"
            ),
            params![cutoff, utc_now()],
        )?;
        transaction.execute(
            &format!(
                // Every column is NAMED on both sides rather than `select m.*, j.…` (sc-21484).
                // The history mirror is created by `create table … as select`, so on a fresh
                // database its column ORDER matches `generation_metrics` — but a column added
                // later by `ensure_column` is appended, and on an existing database that puts it
                // after the `j_*` identity columns here while the select still produces it before
                // them. The arity matches either way, so a positional insert would not fail: it
                // would write `j_type` into the new column and shift every value after it. Naming
                // the columns makes the mapping independent of physical order in both tables.
                "insert or replace into generation_metrics_history (
                     job_id, model, quant_label, quant_bits, source_codec,
                     execution_representation, veda_execution_json, attention_execution_json, sampler, scheduler, scheduler_shift, steps,
                     image_count, guidance_scale, true_cfg_scale, guidance_method, use_pid,
                     pid_target, width, height, seed, loras_json, load_ms, sample_ms, decode_ms,
                     total_ms, peak_memory_bytes, peak_memory_pct, peak_gpu_load_pct, backend,
                     updated_at, j_type, j_status, j_project_id, j_created_at
                 )
                 select m.job_id, m.model, m.quant_label, m.quant_bits, m.source_codec,
                        m.execution_representation, m.veda_execution_json, m.attention_execution_json, m.sampler, m.scheduler, m.scheduler_shift,
                        m.steps, m.image_count, m.guidance_scale, m.true_cfg_scale,
                        m.guidance_method, m.use_pid, m.pid_target, m.width, m.height, m.seed,
                        m.loras_json, m.load_ms, m.sample_ms, m.decode_ms, m.total_ms,
                        m.peak_memory_bytes, m.peak_memory_pct, m.peak_gpu_load_pct, m.backend,
                        m.updated_at, j.type, j.status, j.project_id, j.created_at
                   from generation_metrics m join jobs j on j.id = m.job_id
                  where m.job_id in ({purged_ids})"
            ),
            purge_params,
        )?;
        transaction.execute(
            &format!(
                "delete from generation_metrics where job_id in \
                 ({purged_ids})"
            ),
            purge_params,
        )?;
        transaction.execute(
            "delete from generation_metrics
              where not exists (select 1 from jobs where jobs.id = generation_metrics.job_id)",
            [],
        )?;
        // Per-item results are queue history owned by their job: they go with it.
        transaction.execute(
            &format!(
                "delete from job_result_items where job_id in \
                 ({purged_ids})"
            ),
            purge_params,
        )?;
        let deleted = transaction.execute(
            &format!("delete from jobs indexed by idx_jobs_terminal_completed where {predicate}"),
            purge_params,
        )?;
        transaction.commit()?;
        Ok(deleted)
    }

    pub fn mark_interrupted_on_startup(&self) -> JobsStoreResult<Vec<JobSnapshot>> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        // An API-only restart does not stop the separately hosted worker. Preserve an active job
        // only when the durable worker row still proves exact ownership: the worker is busy and
        // names this job as its current job. Its next heartbeat keeps that ownership live; an
        // idle heartbeat from a restarted same-ID worker or the ordinary stale-worker sweep
        // reclaims it. Everything else is already orphaned and must become terminal here.
        let interrupted = self.list_startup_stranded_active_jobs_on_connection(&transaction)?;
        // A `pending_caption` job (sc-9120) is owned by an API-side background task, not a worker,
        // so an API restart LOSES its caption watcher — the row would otherwise sit un-claimable
        // forever (it is not `queued`, so no worker claims it, and it is not an ACTIVE status, so
        // the interrupt sweep above skips it). RECOVER it instead of failing it: promote it to
        // `queued` with its ORIGINAL prompt (the payload was never rewritten), so the job still
        // dispatches and the worker's format-guard + reseed net produces a render. Degrading is
        // strictly better than interrupting: the user's job survives the restart.
        let stranded_pending: Vec<JobSnapshot> =
            self.list_jobs_by_status_on_connection(&transaction, &["pending_caption"])?;
        let stranded_pending_ids = stranded_pending
            .iter()
            .map(|job| job.id.clone())
            .collect::<Vec<_>>();
        let interrupted_ids = interrupted
            .iter()
            .map(|job| job.id.clone())
            .collect::<Vec<_>>();
        let now = utc_now();
        transaction.execute(
            &format!(
                "
            update jobs
               set status = 'interrupted',
                   stage = 'interrupted',
                   message = 'Job was interrupted by a backend restart.',
                   error = 'The backend restarted before this job finished.',
                   completed_at = ?1,
                   updated_at = ?1,
                   worker_id = null,
                   attempt_token = null
             where status in ({active})
               and not exists (
                   select 1 from workers
                    where workers.id = jobs.worker_id
                      and workers.status = 'busy'
                      and workers.current_job_id = jobs.id
               )
            ",
                active = active_statuses_sql()
            ),
            params![now],
        )?;
        transaction.execute(
            "
            update jobs
               set status = 'queued',
                   stage = 'queued',
                   message = 'Waiting for an available worker.',
                   updated_at = ?1
             where status = 'pending_caption'
            ",
            params![now],
        )?;
        transaction.execute(
            // sc-16260: `status_reason` is cleared alongside the status everywhere `offline` is
            // written. It describes why an ALIVE worker withdrew its capabilities; on a worker we
            // have just declared gone it is stale by construction, and `GET /api/v1/workers` would
            // otherwise keep handing clients a host remedy for a worker that is no longer there.
            // The private source-claim inventory is dropped with it: a claim set only means
            // something for a live worker (see `JobsStoreError::PortableSourceClaimsRequired`).
            &format!(
                "update workers
                    set status = 'offline', current_job_id = null, status_reason = null
                  where status != 'offline'
                    and not exists (
                        select 1 from jobs
                         where jobs.worker_id = workers.id
                           and jobs.id = workers.current_job_id
                           and jobs.status in ({active})
                    )",
                active = active_statuses_sql()
            ),
            [],
        )?;
        let updated_ids = interrupted_ids
            .iter()
            .chain(stranded_pending_ids.iter())
            .cloned()
            .collect::<Vec<_>>();
        let updated_jobs = self.jobs_by_ids(&transaction, &updated_ids)?;
        transaction.commit()?;
        Ok(updated_jobs)
    }

    pub fn create_job(&self, request: CreateJob) -> JobsStoreResult<JobSnapshot> {
        self.create_job_with_model_provenance(request, None)
    }

    /// Enqueue and freeze a SERVER-VALIDATED source projection in one transaction, before a worker
    /// can claim the row. Raw client payload metadata is never a value for this argument.
    pub fn create_job_with_model_provenance(
        &self,
        request: CreateJob,
        provenance: Option<&Value>,
    ) -> JobsStoreResult<JobSnapshot> {
        self.create_job_with_download_binding(request, provenance, None)
    }

    /// The binding is a server-validated typed-download selection, never request metadata.
    pub fn create_job_with_download_binding(
        &self,
        request: CreateJob,
        provenance: Option<&Value>,
        binding: Option<&Value>,
    ) -> JobsStoreResult<JobSnapshot> {
        self.create_job_with_portable_binding(request, provenance, binding, None)
    }

    pub fn create_job_with_portable_binding(
        &self,
        request: CreateJob,
        provenance: Option<&Value>,
        download_binding: Option<&Value>,
        portable_binding: Option<&Value>,
    ) -> JobsStoreResult<JobSnapshot> {
        self.create_job_with_portable_binding_once(
            request,
            provenance,
            download_binding,
            portable_binding,
            None,
            false,
        )
    }

    /// An API-owned deterministic id makes durable side-effect recovery safe across a crash
    /// after child enqueue. Existing rows must retain the exact admitted operation.
    pub fn create_job_with_portable_binding_once(
        &self,
        request: CreateJob,
        provenance: Option<&Value>,
        download_binding: Option<&Value>,
        portable_binding: Option<&Value>,
        id: Option<&str>,
        from_image_editor: bool,
    ) -> JobsStoreResult<JobSnapshot> {
        self.create_job_admitted_once(
            request,
            provenance,
            download_binding,
            PortableAdmission::Bound(portable_binding),
            id,
            from_image_editor,
        )
    }

    /// [`Self::create_job_with_portable_binding_once`] for a job whose model files are still being
    /// verified (SW-7527): created `pending_verification` without a binding, recording `next`, the
    /// status [`Self::promote_pending_verification_job`] moves it to once they verify.
    pub fn create_job_verifying_once(
        &self,
        mut request: CreateJob,
        provenance: Option<&Value>,
        download_binding: Option<&Value>,
        next: JobStatus,
        id: Option<&str>,
        from_image_editor: bool,
    ) -> JobsStoreResult<JobSnapshot> {
        request.initial_status = Some(JobStatus::PendingVerification);
        self.create_job_admitted_once(
            request,
            provenance,
            download_binding,
            PortableAdmission::Verifying(next),
            id,
            from_image_editor,
        )
    }

    fn create_job_admitted_once(
        &self,
        request: CreateJob,
        provenance: Option<&Value>,
        download_binding: Option<&Value>,
        portable: PortableAdmission<'_>,
        id: Option<&str>,
        from_image_editor: bool,
    ) -> JobsStoreResult<JobSnapshot> {
        let portable_binding = match portable {
            PortableAdmission::Bound(binding) => binding,
            PortableAdmission::Verifying(_) => None,
        };
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if let Some(id) = id {
            match self.get_job_on_connection(&transaction, id) {
                Ok(job)
                    if job.job_type == request.job_type
                        && job.payload == request.payload
                        && job.requested_gpu == request.requested_gpu
                        && job.project_id == request.project_id
                        && job.project_name == request.project_name
                        && job.source_job_id == request.source_job_id
                        && job.duplicate_of_job_id == request.duplicate_of_job_id =>
                {
                    let contexts: (Option<String>, Option<String>, Option<String>) = transaction.query_row(
                        "select model_provenance_json, download_binding_json, portable_model_binding_json from jobs where id = ?1",
                        [id], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
                    let stored_binding: Option<Value> = contexts
                        .2
                        .as_deref()
                        .map(serde_json::from_str)
                        .transpose()?;
                    // A repeat of a request whose model-file verification has not finished on one
                    // side (SW-7527) carries no binding there yet: the existing job is the same
                    // operation, and its own verification writes the binding.
                    let binding_matches = match (&portable, stored_binding.as_ref()) {
                        (PortableAdmission::Verifying(_), _) => true,
                        (PortableAdmission::Bound(Some(_)), None) => {
                            job.status == JobStatus::PendingVerification
                        }
                        (PortableAdmission::Bound(expected), stored) => stored == *expected,
                    };
                    if !binding_matches {
                        return Err(JobsStoreError::InvalidStatus(
                            "Idempotent job authorization changed".into(),
                        ));
                    }
                    for (stored, expected) in
                        [(&contexts.0, provenance), (&contexts.1, download_binding)]
                    {
                        let stored: Option<Value> =
                            stored.as_deref().map(serde_json::from_str).transpose()?;
                        if stored.as_ref() != expected {
                            return Err(JobsStoreError::InvalidStatus(
                                "Idempotent job authorization changed".into(),
                            ));
                        }
                    }
                    return Ok(job);
                }
                Ok(_) => {
                    return Err(JobsStoreError::InvalidStatus(
                        "Idempotent job id already names a different operation".into(),
                    ))
                }
                Err(JobsStoreError::NotFound(_)) => {}
                Err(error) => return Err(error),
            }
        }
        let job = self.create_job_on_connection(
            &transaction,
            request,
            id.map(str::to_owned),
            provenance,
            from_image_editor,
        )?;
        Self::write_download_binding(&transaction, &job.id, download_binding)?;
        Self::write_portable_binding(&transaction, &job.id, portable_binding)?;
        if let PortableAdmission::Verifying(next) = portable {
            Self::write_model_verification_next(&transaction, &job.id, &next)?;
        }
        transaction.commit()?;
        Ok(job)
    }

    /// Record the status a job awaiting model-file verification moves to once verified.
    fn write_model_verification_next(
        connection: &Connection,
        job_id: &str,
        next: &JobStatus,
    ) -> JobsStoreResult<()> {
        connection.execute(
            "update jobs set model_verification_next = ?1 where id = ?2",
            params![next.as_str(), job_id],
        )?;
        Ok(())
    }

    /// The status a job created while its model files were being verified moves to once they
    /// verify (SW-7527). `None` for a job that never awaited verification, and for one whose
    /// verified binding has been written.
    pub fn model_verification_next(&self, job_id: &str) -> JobsStoreResult<Option<JobStatus>> {
        let connection = self.open_connection()?;
        let stored: Option<String> = connection
            .query_row(
                "select model_verification_next from jobs where id = ?1",
                params![job_id],
                |row| row.get(0),
            )
            .optional()?
            .ok_or_else(|| JobsStoreError::NotFound(job_id.to_owned()))?;
        Ok(stored.map(|status| parse_string_enum(&status)))
    }

    /// Whether `job_id` was created while its model files were being verified and never got the
    /// verified binding (it was canceled or failed first, SW-7527). A replay of such a job has no
    /// admitted bytes to keep, so it captures its binding afresh.
    pub fn model_verification_unfinished(&self, job_id: &str) -> JobsStoreResult<bool> {
        let connection = self.open_connection()?;
        // One line: the worker's literal-walker self-check caps this file's multi-line literals.
        const UNFINISHED: &str = "select model_verification_next is not null and \
                                  portable_model_binding_json is null from jobs where id = ?1";
        connection
            .query_row(UNFINISHED, params![job_id], |row| row.get::<_, bool>(0))
            .optional()?
            .ok_or_else(|| JobsStoreError::NotFound(job_id.to_owned()))
    }

    fn write_portable_binding(
        connection: &Connection,
        job_id: &str,
        binding: Option<&Value>,
    ) -> JobsStoreResult<()> {
        if let Some(binding) = binding {
            let typed: crate::model_artifacts::portable_binding::PortableJobBinding =
                serde_json::from_value(binding.clone())?;
            typed
                .validate()
                .map_err(|error| JobsStoreError::InvalidStatus(error.to_string()))?;
            connection.execute(
                "update jobs set portable_model_binding_json = ?1 where id = ?2",
                params![serde_json::to_string(binding)?, job_id],
            )?;
        }
        Ok(())
    }

    /// Private portable source commitment. Public job snapshots do not contain this field.
    pub fn portable_model_binding(&self, job_id: &str) -> JobsStoreResult<Option<Value>> {
        let connection = self.open_connection()?;
        Self::read_portable_binding(&connection, job_id)
    }

    /// Small bounded batch for the API's historical source upgrade before a worker claim.
    /// The claim selector itself never admits an unbound model job, even if this batch cannot
    /// authenticate it or a worker speaks only the versionless protocol. The exclusions mirror
    /// [`crate::model_artifacts::portable_binding::model_free_job`] exactly, including its JSON
    /// boolean typing (`1` is not `true`), so every row the claim gate treats as a model job is
    /// offered to the upgrade.
    pub fn unbound_queued_model_jobs(&self, limit: usize) -> JobsStoreResult<Vec<JobSnapshot>> {
        let connection = self.open_connection()?;
        let mut statement = connection.prepare(
            "select * from jobs where status = 'queued' and portable_model_binding_json is null
             and historical_source_retry_after <= ?2
             and type not in ('placeholder','frame_extract','timeline_export',
                              'dataset_parquet_import','model_import','lora_import',
                              'model_download','lora_download','ref_mod_import',
                              'image_dlss5')
             and not (type in ('lora_train','control_training')
                      and coalesce(json_type(payload_json, '$.dryRun'), '') = 'true')
             and not (type = 'training_caption'
                      and coalesce(json_type(payload_json, '$.mode'), '') = 'text'
                      and json_extract(payload_json, '$.mode') = 'triggerOnly')
             and not (type = 'catalog_analysis'
                      and coalesce(json_type(payload_json, '$.structuredAnalysisEnabled'), '') = 'false'
                      and coalesce(json_type(payload_json, '$.visionAnalysisEnabled'), '') = 'false'
                      and coalesce(json_type(payload_json, '$.semanticEmbeddingsEnabled'), '') = 'false')
             and not (type in ('person_detect','person_track')
                      and coalesce(json_type(payload_json, '$.preview'), '') = 'true')
             and not (type = 'dataset_batch_describe'
                      and coalesce(json_type(payload_json, '$.measureOnly'), '') = 'true')
             order by historical_source_attempts asc, queue_rank desc,
                      created_at asc, rowid asc limit ?1",
        )?;
        let jobs = statement
            .query_map(params![limit.min(8) as i64, now_unix_seconds()], row_to_job)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(jobs)
    }

    /// Install a validated historical carrier and its canonical payload in one transaction.
    /// A raced cancel, claim, payload edit or competing upgrade leaves this row untouched.
    pub fn bind_historical_queued_job(
        &self,
        original: &JobSnapshot,
        canonical_payload: &Map<String, Value>,
        binding: &Value,
    ) -> JobsStoreResult<bool> {
        let typed: crate::model_artifacts::portable_binding::PortableJobBinding =
            serde_json::from_value(binding.clone())?;
        typed
            .validate()
            .map_err(|error| JobsStoreError::InvalidStatus(error.to_string()))?;
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = self.get_job_on_connection(&transaction, &original.id)?;
        if current.status != JobStatus::Queued
            || current.payload != original.payload
            || current.requested_gpu != original.requested_gpu
            || Self::read_portable_binding(&transaction, &original.id)?.is_some()
        {
            return Ok(false);
        }
        let facts = ClaimRoutingFacts::from_parts(&current.job_type, canonical_payload);
        let updated = transaction.execute(
            "update jobs set payload_json = ?1, portable_model_binding_json = ?2,
                    payload_revision = payload_revision + 1,
                    claim_facts_version = ?3, claim_payload_revision = payload_revision + 1,
                    claim_mlx_eligible = ?4, claim_candle_eligible = ?5,
                    claim_candle_pose_reject = ?6, claim_training_mlx_only = ?7,
                    claim_seedvr2_upscale = ?8, claim_required_capability = ?9,
                    claim_real_training = ?10, claim_model_key_1 = ?11,
                    claim_model_key_2 = ?12, claim_model_key_3 = ?13,
                    claim_model_key_4 = ?14, updated_at = ?15, claim_requires_nvfp4 = ?17
              where id = ?16 and status = 'queued' and portable_model_binding_json is null",
            params![
                dumps(canonical_payload)?,
                serde_json::to_string(binding)?,
                CLAIM_ROUTING_FACTS_VERSION,
                i64::from(facts.mlx_eligible),
                i64::from(facts.candle_eligible),
                i64::from(facts.candle_pose_reject),
                i64::from(facts.training_mlx_only),
                i64::from(facts.seedvr2_upscale),
                facts.required_capability.as_str(),
                i64::from(facts.real_training),
                facts.model_key(0),
                facts.model_key(1),
                facts.model_key(2),
                facts.model_key(3),
                utc_now(),
                original.id,
                i64::from(facts.requires_nvfp4),
            ],
        )?;
        transaction.commit()?;
        Ok(updated == 1)
    }

    /// Fail a historical carrier whose source identity or bytes conflict with its original
    /// declaration. `reason` names the conflict so the job says why it can never run.
    pub fn fail_historical_unbound_queued_job(
        &self,
        original: &JobSnapshot,
        reason: &str,
    ) -> JobsStoreResult<Option<JobSnapshot>> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = self.get_job_on_connection(&transaction, &original.id)?;
        if current.status != JobStatus::Queued
            || current.payload != original.payload
            || current.requested_gpu != original.requested_gpu
            || Self::read_portable_binding(&transaction, &original.id)?.is_some()
        {
            return Ok(None);
        }
        let now = utc_now();
        let message = if reason.trim().is_empty() {
            "Historical model source could not be verified".to_owned()
        } else {
            format!(
                "Historical model source could not be verified: {}",
                reason.trim()
            )
        };
        transaction.execute(
            "update jobs set status = 'failed', stage = 'failed',
                    message = ?3, error = ?3,
                    completed_at = ?1, updated_at = ?1, worker_id = null
              where id = ?2 and status = 'queued' and portable_model_binding_json is null",
            params![now, original.id, message],
        )?;
        let failed = self.get_job_on_connection(&transaction, &original.id)?;
        transaction.commit()?;
        Ok(Some(failed))
    }

    /// A valid original carrier can wait for a compatible worker's exact source claim. Rotate it
    /// behind untried historical jobs so a fixed prefix cannot starve the rest of the queue.
    pub fn defer_historical_queued_job(&self, original: &JobSnapshot) -> JobsStoreResult<()> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let current = self.get_job_on_connection(connection, &original.id)?;
        if current.status == JobStatus::Queued
            && current.payload == original.payload
            && current.requested_gpu == original.requested_gpu
        {
            connection.execute(
                "update jobs set historical_source_attempts = historical_source_attempts + 1,
                        historical_source_retry_after = ?2
                  where id = ?1 and status = 'queued' and portable_model_binding_json is null",
                params![original.id, now_unix_seconds() + 30],
            )?;
        }
        Ok(())
    }

    fn read_portable_binding(
        connection: &Connection,
        job_id: &str,
    ) -> JobsStoreResult<Option<Value>> {
        let encoded: Option<String> = connection
            .query_row(
                "select portable_model_binding_json from jobs where id = ?1",
                params![job_id],
                |row| row.get(0),
            )
            .optional()?
            .ok_or_else(|| JobsStoreError::NotFound(job_id.to_owned()))?;
        encoded
            .map(|value| serde_json::from_str(&value).map_err(Into::into))
            .transpose()
    }

    fn write_download_binding(
        connection: &Connection,
        job_id: &str,
        binding: Option<&Value>,
    ) -> JobsStoreResult<()> {
        if let Some(binding) = binding {
            connection.execute(
                "update jobs set download_binding_json = ?1 where id = ?2",
                params![dumps(binding)?, job_id],
            )?;
        }
        Ok(())
    }

    /// Private authorization context, intentionally excluded from JobSnapshot.
    pub fn download_binding(&self, job_id: &str) -> JobsStoreResult<Option<Value>> {
        let connection = self.open_connection()?;
        let encoded: Option<String> = connection
            .query_row(
                "select download_binding_json from jobs where id = ?1",
                params![job_id],
                |row| row.get(0),
            )
            .optional()?
            .ok_or_else(|| JobsStoreError::NotFound(job_id.to_owned()))?;
        encoded
            .map(|value| serde_json::from_str(&value).map_err(Into::into))
            .transpose()
    }

    /// Create a job under a caller-supplied id. Used when the payload must
    /// reference its own job id before insertion — e.g. a `lora_train` job whose
    /// resolved [`crate::training::TrainingPlan`] embeds `jobId`/`sourceJobId`.
    /// The id must be unique; a collision surfaces as a SQLite error.
    pub fn create_job_with_id(
        &self,
        id: String,
        request: CreateJob,
    ) -> JobsStoreResult<JobSnapshot> {
        self.create_job_with_id_and_portable_binding(id, request, None)
    }

    pub fn create_job_with_id_and_portable_binding(
        &self,
        id: String,
        request: CreateJob,
        portable_binding: Option<&Value>,
    ) -> JobsStoreResult<JobSnapshot> {
        self.create_job_with_id_owning_output(id, request, portable_binding, None)
    }

    /// [`Self::create_job_with_id_and_portable_binding`] for a request that made `owned_output`
    /// for the job. When the job is created still verifying its model files (SW-7527), the
    /// directory is recorded with it in the same transaction, so a failed verification removes
    /// exactly that directory ([`Self::model_verification_owned_output`]).
    pub fn create_job_with_id_owning_output(
        &self,
        id: String,
        request: CreateJob,
        portable_binding: Option<&Value>,
        owned_output: Option<&str>,
    ) -> JobsStoreResult<JobSnapshot> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let job = self.create_job_on_connection(&transaction, request, Some(id), None, false)?;
        Self::write_portable_binding(&transaction, &job.id, portable_binding)?;
        if let Some(owned_output) =
            owned_output.filter(|_| job.status == JobStatus::PendingVerification)
        {
            transaction.execute(
                "update jobs set model_verification_owned_output = ?1 where id = ?2",
                params![owned_output, job.id],
            )?;
        }
        transaction.commit()?;
        Ok(job)
    }

    /// The directory the request that created `job_id` made for it while its model files were
    /// still being verified, if any (SW-7527). Cleared once the files verify.
    pub fn model_verification_owned_output(&self, job_id: &str) -> JobsStoreResult<Option<String>> {
        let connection = self.open_connection()?;
        connection
            .query_row(
                "select model_verification_owned_output from jobs where id = ?1",
                params![job_id],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()?
            .ok_or_else(|| JobsStoreError::NotFound(job_id.to_owned()))
    }

    /// [`Self::create_job_with_id_and_portable_binding`] for a job whose model files are still
    /// being verified (SW-7527): no binding yet, and `next` recorded as the status it holds once
    /// they verify (`pending_workflow` for a composed workflow parent that is created in it).
    pub fn create_job_with_id_verifying(
        &self,
        id: String,
        request: CreateJob,
        next: JobStatus,
    ) -> JobsStoreResult<JobSnapshot> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let job = self.create_job_on_connection(&transaction, request, Some(id), None, false)?;
        Self::write_model_verification_next(&transaction, &job.id, &next)?;
        transaction.commit()?;
        Ok(job)
    }

    /// Read the immutable handoff after a restart without guessing from mutable model metadata.
    pub fn model_provenance(&self, job_id: &str) -> JobsStoreResult<Option<Value>> {
        let connection = self.open_connection()?;
        let stored: Option<String> = connection
            .query_row(
                "select model_provenance_json from jobs where id = ?1",
                params![job_id],
                |row| row.get(0),
            )
            .optional()?
            .ok_or_else(|| JobsStoreError::NotFound(job_id.to_owned()))?;
        stored
            .map(|value| serde_json::from_str(&value).map_err(Into::into))
            .transpose()
    }

    /// Promote a `pending_caption` job to `queued`, optionally rewriting its payload first
    /// (sc-9120). This is the ONE method that patches a created job's payload: the Ideogram 4
    /// auto-caption background task calls it with `Some(new_payload)` once the magic-prompt
    /// expansion lands (rewriting `payload.prompt` to the rich caption), or with `None` to
    /// degrade the job to `queued` with its original prompt when the expansion is
    /// unavailable/times out — either way the job becomes claimable and the worker's
    /// format-guard + reseed net remains the fallback.
    ///
    /// Race-free by construction: it runs under `BEGIN IMMEDIATE` and the UPDATE is guarded by
    /// `status = 'pending_caption'`, so if the job was canceled (→ `canceled`) or already
    /// recovered on a restart (→ `queued`) in the meantime, the UPDATE matches zero rows and the
    /// method reports `promoted = false` WITHOUT clobbering the newer status. The returned
    /// snapshot always reflects the row's current state.
    ///
    /// `new_payload` fully REPLACES the stored payload (the caller reads the current payload,
    /// rewrites `prompt`, and passes the whole object back), matching how `retry`/`duplicate`
    /// carry a full payload — there is no partial-merge ambiguity.
    pub fn promote_pending_caption_job(
        &self,
        job_id: &str,
        new_payload: Option<Map<String, Value>>,
    ) -> JobsStoreResult<PendingCaptionPromotion> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = utc_now();
        let affected = match new_payload {
            Some(payload) => {
                let job_type = transaction
                    .query_row(
                        "select type from jobs where id = ?1",
                        params![job_id],
                        |row| row.get::<_, String>(0),
                    )
                    .optional()?
                    .map(|value| parse_string_enum(&value))
                    .ok_or_else(|| JobsStoreError::NotFound(job_id.to_owned()))?;
                let facts = ClaimRoutingFacts::from_parts(&job_type, &payload);
                transaction.execute(
                    "
                update jobs
                   set payload_json = ?1,
                       status = 'queued',
                       stage = 'queued',
                       message = 'Waiting for an available worker.',
                       updated_at = ?2,
                       claim_facts_version = ?4,
                       claim_payload_revision = payload_revision + 1,
                       claim_mlx_eligible = ?5,
                       claim_candle_eligible = ?6,
                       claim_candle_pose_reject = ?7,
                       claim_training_mlx_only = ?8,
                       claim_seedvr2_upscale = ?9,
                       claim_required_capability = ?10,
                       claim_real_training = ?11,
                       claim_model_key_1 = ?12,
                       claim_model_key_2 = ?13,
                       claim_model_key_3 = ?14,
                       claim_model_key_4 = ?15,
                       claim_requires_nvfp4 = ?16
                 where id = ?3 and status = 'pending_caption'
                ",
                    params![
                        dumps(&payload)?,
                        now,
                        job_id,
                        CLAIM_ROUTING_FACTS_VERSION,
                        i64::from(facts.mlx_eligible),
                        i64::from(facts.candle_eligible),
                        i64::from(facts.candle_pose_reject),
                        i64::from(facts.training_mlx_only),
                        i64::from(facts.seedvr2_upscale),
                        facts.required_capability.as_str(),
                        i64::from(facts.real_training),
                        facts.model_key(0),
                        facts.model_key(1),
                        facts.model_key(2),
                        facts.model_key(3),
                        i64::from(facts.requires_nvfp4),
                    ],
                )?
            }
            None => transaction.execute(
                "
                update jobs
                   set status = 'queued',
                       stage = 'queued',
                       message = 'Waiting for an available worker.',
                       updated_at = ?1
                 where id = ?2 and status = 'pending_caption'
                ",
                params![now, job_id],
            )?,
        };
        let job = self.get_job_on_connection(&transaction, job_id)?;
        transaction.commit()?;
        Ok(PendingCaptionPromotion {
            promoted: affected > 0,
            job,
        })
    }

    /// Replace a composed workflow parent's payload while it remains non-claimable. Used to attach
    /// the ordinary raster child id and, later, its authoritative persisted asset facts.
    pub fn update_pending_workflow_payload(
        &self,
        job_id: &str,
        payload: Map<String, Value>,
    ) -> JobsStoreResult<PendingWorkflowTransition> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = utc_now();
        let facts_job_type = transaction
            .query_row(
                "select type from jobs where id = ?1",
                params![job_id],
                |row| row.get::<_, String>(0),
            )
            .optional()?
            .map(|value| parse_string_enum(&value))
            .ok_or_else(|| JobsStoreError::NotFound(job_id.to_owned()))?;
        let facts = ClaimRoutingFacts::from_parts(&facts_job_type, &payload);
        let affected = transaction.execute(
            "update jobs
                set payload_json = ?1,
                    updated_at = ?2,
                    claim_facts_version = ?4,
                    claim_payload_revision = payload_revision + 1,
                    claim_mlx_eligible = ?5,
                    claim_candle_eligible = ?6,
                    claim_candle_pose_reject = ?7,
                    claim_training_mlx_only = ?8,
                    claim_seedvr2_upscale = ?9,
                    claim_required_capability = ?10,
                    claim_real_training = ?11,
                    claim_model_key_1 = ?12,
                    claim_model_key_2 = ?13,
                    claim_model_key_3 = ?14,
                    claim_model_key_4 = ?15,
                    claim_requires_nvfp4 = ?16
              where id = ?3 and status = 'pending_workflow'",
            params![
                dumps(&payload)?,
                now,
                job_id,
                CLAIM_ROUTING_FACTS_VERSION,
                i64::from(facts.mlx_eligible),
                i64::from(facts.candle_eligible),
                i64::from(facts.candle_pose_reject),
                i64::from(facts.training_mlx_only),
                i64::from(facts.seedvr2_upscale),
                facts.required_capability.as_str(),
                i64::from(facts.real_training),
                facts.model_key(0),
                facts.model_key(1),
                facts.model_key(2),
                facts.model_key(3),
                i64::from(facts.requires_nvfp4),
            ],
        )?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        transaction.commit()?;
        Ok(PendingWorkflowTransition {
            changed: affected > 0,
            job,
        })
    }

    /// Atomically make a fully resolved composed workflow parent claimable. No incomplete parent
    /// payload can pass this boundary, and a concurrent cancel cannot be resurrected.
    pub fn promote_pending_workflow_job(
        &self,
        job_id: &str,
        payload: Map<String, Value>,
    ) -> JobsStoreResult<PendingWorkflowTransition> {
        let updated = self.update_pending_workflow_payload(job_id, payload)?;
        if !updated.changed {
            return Ok(updated);
        }
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = utc_now();
        let affected = transaction.execute(
            "update jobs
                set status = 'queued', stage = 'queued',
                    message = 'Source image ready. Waiting for an available vector worker.',
                    updated_at = ?1
              where id = ?2 and status = 'pending_workflow'",
            params![now, job_id],
        )?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        transaction.commit()?;
        Ok(PendingWorkflowTransition {
            changed: affected > 0,
            job,
        })
    }

    /// Terminate a still-pending workflow parent after its child fails or becomes unusable.
    pub fn terminate_pending_workflow_job(
        &self,
        job_id: &str,
        status: JobStatus,
        message: &str,
        error: Option<&str>,
    ) -> JobsStoreResult<PendingWorkflowTransition> {
        if !matches!(
            status,
            JobStatus::Failed | JobStatus::Canceled | JobStatus::Interrupted
        ) {
            return Err(JobsStoreError::InvalidStatus(status.as_str().to_owned()));
        }
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = utc_now();
        let affected = transaction.execute(
            "update jobs
                set status = ?1, stage = ?1, progress = 1, message = ?2, error = ?3,
                    completed_at = ?4, canceled_at = case when ?1 = 'canceled' then ?4 else canceled_at end,
                    updated_at = ?4
              where id = ?5 and status = 'pending_workflow'",
            params![status.as_str(), message, error, now, job_id],
        )?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        transaction.commit()?;
        Ok(PendingWorkflowTransition {
            changed: affected > 0,
            job,
        })
    }

    /// Every job still waiting on API-side model-file verification (SW-7527), so startup can
    /// restart each verification: the task that owned it did not survive the restart.
    pub fn pending_verification_jobs(&self) -> JobsStoreResult<Vec<JobSnapshot>> {
        let connection = self.open_connection()?;
        self.list_jobs_by_status_on_connection(&connection, &["pending_verification"])
    }

    /// Composed workflow parents still waiting for their portable binding: the parent was created
    /// while its model files were being verified (SW-7527).
    pub fn unbound_pending_workflow_jobs(&self) -> JobsStoreResult<Vec<JobSnapshot>> {
        let connection = self.open_connection()?;
        let mut statement = connection.prepare(
            "select * from jobs where status = 'pending_workflow'
               and portable_model_binding_json is null order by created_at asc",
        )?;
        let jobs = collect_jobs(statement.query_map([], row_to_job)?)?;
        Ok(jobs)
    }

    /// Record model-file verification progress on a job that is still `pending_verification`.
    pub fn update_pending_verification_progress(
        &self,
        job_id: &str,
        progress: f64,
        message: &str,
    ) -> JobsStoreResult<PendingWorkflowTransition> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let affected = transaction.execute(
            "update jobs set progress = ?1, message = ?2, updated_at = ?3
              where id = ?4 and status = 'pending_verification'",
            params![progress.clamp(0.0, 1.0), message, utc_now(), job_id],
        )?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        transaction.commit()?;
        Ok(PendingWorkflowTransition {
            changed: affected > 0,
            job,
        })
    }

    /// Bind the verified model sources and move the job on in one transaction: to `queued`
    /// (claimable), or to `pending_caption` when an Ideogram auto-caption still has to land. Only
    /// a job that is still `pending_verification` moves, so a cancel that won the race stays
    /// canceled. `binding` is `None` only for a model-free job; a binding written at creation (a
    /// frozen replay) is kept when `binding` is `None`.
    pub fn promote_pending_verification_job(
        &self,
        job_id: &str,
        binding: Option<&Value>,
        next: JobStatus,
    ) -> JobsStoreResult<PendingWorkflowTransition> {
        let message = match next {
            JobStatus::Queued => "Waiting for an available worker.",
            JobStatus::PendingCaption => "Preparing the prompt before dispatch.",
            other => {
                return Err(JobsStoreError::InvalidInitialStatus(
                    other.as_str().to_owned(),
                ))
            }
        };
        if let Some(binding) = binding {
            let typed: crate::model_artifacts::portable_binding::PortableJobBinding =
                serde_json::from_value(binding.clone())?;
            typed
                .validate()
                .map_err(|error| JobsStoreError::InvalidStatus(error.to_string()))?;
        }
        let encoded = binding.map(serde_json::to_string).transpose()?;
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let affected = transaction.execute(
            "update jobs
                set status = ?4, stage = ?4, progress = 0, message = ?5,
                    portable_model_binding_json = coalesce(?1, portable_model_binding_json),
                    model_verification_next = null, model_verification_owned_output = null,
                    updated_at = ?2
              where id = ?3 and status = 'pending_verification'",
            params![encoded, utc_now(), job_id, next.as_str(), message],
        )?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        transaction.commit()?;
        Ok(PendingWorkflowTransition {
            changed: affected > 0,
            job,
        })
    }

    /// Fail a job whose model files did not verify. `error` is the verification's own message, so
    /// the job names the file that failed and why.
    pub fn fail_pending_verification_job(
        &self,
        job_id: &str,
        error: &str,
    ) -> JobsStoreResult<PendingWorkflowTransition> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = utc_now();
        let affected = transaction.execute(
            "update jobs
                set status = 'failed', stage = 'failed', progress = 1,
                    message = 'Model-file verification failed.', error = ?1,
                    completed_at = ?2, updated_at = ?2
              where id = ?3 and status = 'pending_verification'",
            params![error, now, job_id],
        )?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        transaction.commit()?;
        Ok(PendingWorkflowTransition {
            changed: affected > 0,
            job,
        })
    }

    /// Attach the verified portable binding to a composed workflow parent created while its model
    /// files were still being verified. The parent stays `pending_workflow`; only an unbound parent
    /// that is still pending is written.
    pub fn bind_pending_workflow_job(
        &self,
        job_id: &str,
        binding: &Value,
    ) -> JobsStoreResult<PendingWorkflowTransition> {
        let typed: crate::model_artifacts::portable_binding::PortableJobBinding =
            serde_json::from_value(binding.clone())?;
        typed
            .validate()
            .map_err(|error| JobsStoreError::InvalidStatus(error.to_string()))?;
        let encoded = serde_json::to_string(binding)?;
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let affected = transaction.execute(
            "update jobs set portable_model_binding_json = ?1, model_verification_next = null,
                    updated_at = ?2
              where id = ?3 and status = 'pending_workflow'
                and portable_model_binding_json is null",
            params![encoded, utc_now(), job_id],
        )?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        transaction.commit()?;
        Ok(PendingWorkflowTransition {
            changed: affected > 0,
            job,
        })
    }

    /// Find an in-flight (non-terminal) `prompt_refine` job whose payload matches the given
    /// `prompt` + `aspect_ratio`, so a repeated Ideogram auto-caption (an impatient client
    /// re-POSTing the same image job) can REUSE an already-running magic-prompt expansion instead
    /// of stacking a fresh refine job every time (sc-9120 acceptance: retries can't pile up
    /// unbounded refine jobs). Returns the newest such job, or `None` when none is in flight.
    ///
    /// Read-only single-SELECT: no write mutex, relies on WAL reader isolation like `list_jobs`
    /// (sc-8950 / F-148). Matching is by the expander's two inputs — the raw `prompt` and the
    /// reduced `aspectRatio` label — which are exactly what `enqueue_magic_prompt_job` writes, so
    /// two requests that would produce the same expansion collapse onto one refine job.
    pub fn find_reusable_prompt_refine_job(
        &self,
        prompt: &str,
        aspect_ratio: &str,
    ) -> JobsStoreResult<Option<JobSnapshot>> {
        let connection = self.open_connection()?;
        let mut statement = connection.prepare(&format!(
            "
            select * from jobs
             where type = 'prompt_refine'
               and status not in ({terminal})
             order by created_at desc
            ",
            terminal = terminal_statuses_sql()
        ))?;
        let candidates = collect_jobs(statement.query_map([], row_to_job)?)?;
        Ok(candidates.into_iter().find(|job| {
            let payload = &job.payload;
            payload.get("task").and_then(Value::as_str) == Some("magic_prompt")
                && payload.get("prompt").and_then(Value::as_str) == Some(prompt)
                && payload.get("aspectRatio").and_then(Value::as_str) == Some(aspect_ratio)
        }))
    }

    /// Find an in-flight (non-terminal) `model_download` job for `model_id`, so the convert request
    /// boundary can refuse a convert whose source weights are still streaming instead of queueing a
    /// job that fails the moment a worker claims it. Returns the newest such job, or `None`.
    ///
    /// Keyed on the payload `modelId`, not the repo: a shared source repo backs several catalog cards
    /// (the three Anima variants live in `circlestone-labs/Anima`), and converting variant A while
    /// variant B downloads is legitimate — A's own weights are already on disk. The file-presence
    /// half of the gate (`convert_source_state`) covers the rest.
    ///
    /// Read-only single-SELECT: no write mutex, relies on WAL reader isolation like `list_jobs`
    /// (sc-8950 / F-148).
    pub fn find_active_model_download_job(
        &self,
        model_id: &str,
    ) -> JobsStoreResult<Option<JobSnapshot>> {
        let connection = self.open_connection()?;
        let mut statement = connection.prepare(&format!(
            "
            select * from jobs
             where type = 'model_download'
               and status not in ({terminal})
             order by created_at desc
            ",
            terminal = terminal_statuses_sql()
        ))?;
        let candidates = collect_jobs(statement.query_map([], row_to_job)?)?;
        Ok(candidates
            .into_iter()
            .find(|job| job.payload.get("modelId").and_then(Value::as_str) == Some(model_id)))
    }

    pub fn list_jobs(
        &self,
        project_id: Option<&str>,
        status: Option<&str>,
        limit: u32,
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        // Read-only, single-SELECT method: it deliberately does NOT take the
        // process-wide write mutex (sc-8950 / F-148). connect() runs in WAL mode
        // (see `connect`), where a reader takes a consistent snapshot and runs
        // concurrently with an in-flight writer instead of blocking on it. The
        // mutex exists only to serialize WRITES across our own connections; a
        // pure read never mutates and never needs it, so keeping it here would
        // pointlessly stall list/get/summary traffic behind every claim or
        // progress update. All mutating methods still hold the mutex.
        let connection = self.open_connection()?;
        let limit = limit.clamp(1, MAX_LISTED_JOBS);
        let mut bindings: Vec<Box<dyn ToSql>> = Vec::new();
        if let Some(project_id) = project_id {
            bindings.push(Box::new(project_id.to_owned()));
        }
        if let Some(status) = status {
            bindings.push(Box::new(status.to_owned()));
        }
        bindings.push(Box::new(limit));
        let mut statement =
            connection.prepare(&list_jobs_sql(project_id.is_some(), status.is_some()))?;
        let jobs =
            collect_jobs(statement.query_map(params_from_iter(bindings.iter()), row_to_job)?)?;
        Ok(jobs)
    }

    /// Project history independent of the Queue's clear operation and row limit. The
    /// latest revision represents each durable workspace, including stopped reviews.
    pub fn list_long_video_runs(
        &self,
        project_id: &str,
        before_job_id: Option<&str>,
        limit: u32,
    ) -> JobsStoreResult<(Vec<JobSnapshot>, Option<String>)> {
        let mut connection = self.open_connection()?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Deferred)?;
        let before = before_job_id
            .map(|id| {
                transaction
                    .query_row(
                        "select rowid from jobs where id = ?1 and project_id = ?2 \
                         and type = 'video_generate' and json_type(payload_json, '$.longVideoRunId') = 'text'",
                        params![id, project_id],
                        |row| row.get::<_, i64>(0),
                    )
                    .optional()?
                    .ok_or_else(|| JobsStoreError::NotFound(id.to_owned()))
            })
            .transpose()?;
        let limit = limit.clamp(1, 100);
        let mut statement = transaction.prepare(
            "select jobs.* from jobs join (select max(rowid) as newest from jobs \
             where project_id = ?1 and type = 'video_generate' \
             and json_type(payload_json, '$.longVideoRunId') = 'text' \
             group by json_extract(payload_json, '$.longVideoRunId')) runs on jobs.rowid = runs.newest \
             where (?2 is null or jobs.rowid < ?2) order by jobs.rowid desc limit ?3",
        )?;
        let mut jobs =
            collect_jobs(statement.query_map(params![project_id, before, limit + 1], row_to_job)?)?;
        let next_before = if jobs.len() > limit as usize {
            jobs.pop();
            jobs.last().map(|job| job.id.clone())
        } else {
            None
        };
        Ok((jobs, next_before))
    }

    /// Every job still queued or running (any status but completed, failed, canceled or
    /// interrupted), cleared or not, without the queue UI's row cap (SW-6062): an ownership check
    /// that must see every job able to publish or read a file cannot stop at the newest 500.
    pub fn list_unfinished_jobs(&self) -> JobsStoreResult<Vec<JobSnapshot>> {
        let connection = self.open_connection()?;
        let mut statement = connection.prepare(
            "select * from jobs
              where status not in ('completed', 'failed', 'canceled', 'interrupted')
              order by created_at desc",
        )?;
        let jobs = collect_jobs(statement.query_map([], row_to_job)?)?;
        Ok(jobs)
    }

    /// Durable frame references for server-owned motion-caption jobs, including active jobs
    /// and cleared terminal history. Startup must not infer ownership from filenames alone.
    pub fn motion_caption_frame_references(
        &self,
        include_terminal: bool,
    ) -> JobsStoreResult<Vec<(String, bool, String)>> {
        use crate::request_validation::utility_validation::VIDEO_MOTION_DESCRIBE_TASK;

        let connection = self.open_connection()?;
        let mut statement = connection.prepare(&format!(
            "select id, status in ({terminal}), json_extract(payload_json, '$.imagePaths')
               from jobs where (?1 or status not in ({terminal})) and ({MOTION_FRAME_OWNER_SQL})",
            terminal = terminal_statuses_sql(),
        ))?;
        let rows = statement.query_map(
            params![include_terminal, VIDEO_MOTION_DESCRIBE_TASK],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Retained model-import retry inputs, without the queue UI's 500-row cap. Cleared or
    /// completed jobs relinquish ownership; failed, canceled and interrupted jobs remain retryable.
    pub fn model_upload_sources_for_recovery(&self) -> JobsStoreResult<Vec<String>> {
        let connection = self.open_connection()?;
        let mut statement = connection.prepare(
            "select json_extract(payload_json, '$.sourcePath') from jobs
             where type = 'model_import' and status != 'completed' and cleared_at is null
               and json_extract(payload_json, '$.uploadedSourcePath') = 1
               and json_type(payload_json, '$.sourcePath') = 'text'",
        )?;
        let sources = statement
            .query_map([], |row| row.get(0))?
            .collect::<Result<Vec<String>, _>>()?;
        Ok(sources)
    }

    /// Originals remain available through retry and duplicate until the last referencing row is purged.
    /// Failed and canceled attempts can discard partial diagnostic output. Never apply the UI page limit.
    pub fn image_analysis_attachments(&self) -> JobsStoreResult<Vec<(String, String, bool)>> {
        let db = self.open_connection()?;
        let mut stmt = db.prepare("select id, json_extract(payload_json, '$.analysisInputId'),
            status not in ('failed','canceled','interrupted') from jobs where type='image_ai_analysis' and json_type(payload_json, '$.analysisInputId') = 'text'")?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Every non-completed Create-from-Prompt parent that an API restart must resume or clean.
    /// Deliberately unbounded: a durable coordinator cannot strand an older workflow merely because
    /// 500 newer queue rows exist. The JSON predicate is paid once at startup, outside claim paths.
    pub fn list_vector_prompt_workflow_jobs_for_recovery(
        &self,
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        let connection = self.open_connection()?;
        let mut statement = connection.prepare(
            "select * from jobs
              where json_extract(payload_json, '$.workflow.kind') = 'create_from_prompt'
                and status != 'completed'
              order by created_at asc, id asc",
        )?;
        let jobs = collect_jobs(statement.query_map([], row_to_job)?)?;
        Ok(jobs)
    }

    /// Bounded reconnect history ordered by the last durable mutation rather
    /// than creation time. The SSE endpoint supplements this generic history
    /// with every pre-disconnect active id named by the client, so correctness
    /// does not depend on a terminal transition remaining inside this cap.
    pub fn list_jobs_recently_updated(&self, limit: u32) -> JobsStoreResult<Vec<JobSnapshot>> {
        let connection = self.open_connection()?;
        let limit = limit.clamp(1, MAX_LISTED_JOBS);
        let mut statement = connection.prepare(RECENTLY_UPDATED_JOBS_SQL)?;
        let jobs = collect_jobs(statement.query_map(params![limit], row_to_job)?)?;
        Ok(jobs)
    }

    /// Load every retained job named by a reconnecting client, preserving the
    /// requested order and ignoring ids whose rows were already purged. This
    /// supplements the bounded recent-history snapshot with the client's exact
    /// pre-disconnect active set, so an older terminal transition cannot fall
    /// outside that history window.
    pub fn list_existing_jobs_by_ids(
        &self,
        job_ids: &[String],
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        if job_ids.is_empty() {
            return Ok(Vec::new());
        }
        let connection = self.open_connection()?;
        let ids_json = dumps(job_ids)?;
        let mut statement = connection.prepare(
            "select jobs.*
               from json_each(?1) as requested
               join jobs on jobs.id = requested.value
              where jobs.cleared_at is null
              order by cast(requested.key as integer)",
        )?;
        let jobs = collect_jobs(statement.query_map(params![ids_json], row_to_job)?)?;
        Ok(jobs)
    }

    /// Saved LoRA runs (see `SAVED_LORA_RUN_SQL`), including jobs cleared from the queue. Keep
    /// filtering and pagination in SQL so unrelated queue traffic cannot push training history
    /// out of view.
    pub fn list_saved_lora_runs(
        &self,
        project_id: &str,
        offset: u32,
        limit: u32,
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        let connection = self.open_connection()?;
        let mut statement = connection.prepare(&saved_lora_runs_sql())?;
        let jobs = collect_jobs(statement.query_map(
            params![project_id, limit.clamp(1, MAX_LISTED_JOBS), offset],
            row_to_job,
        )?)?;
        Ok(jobs)
    }

    /// A page of a dataset's batch describe jobs, newest first, so the Create Prompt Batch dialog
    /// can rebuild its table from the results those jobs stored. Every retained job counts,
    /// including canceled, interrupted and cleared ones: clearing hides a job from the queue, but
    /// its stored descriptions are still the user's work. `unfinished` keeps only jobs not yet
    /// in a terminal status, so a still-running job is found however many newer jobs exist.
    pub fn list_dataset_batch_describe_jobs(
        &self,
        project_id: &str,
        dataset_id: &str,
        unfinished: bool,
        offset: u32,
        limit: u32,
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        let connection = self.open_connection()?;
        let limit = limit.clamp(1, MAX_LISTED_JOBS);
        let mut statement = connection.prepare(&dataset_batch_describe_jobs_sql(unfinished))?;
        let jobs = collect_jobs(statement.query_map(
            params![
                JobType::DatasetBatchDescribe.as_str(),
                project_id,
                dataset_id,
                limit,
                offset
            ],
            row_to_job,
        )?)?;
        Ok(jobs)
    }

    pub fn get_job(&self, job_id: &str) -> JobsStoreResult<JobSnapshot> {
        // Read-only single-SELECT: no write mutex, relies on WAL reader isolation
        // (sc-8950 / F-148 — see list_jobs for the full rationale).
        let connection = self.open_connection()?;
        self.get_job_on_connection(&connection, job_id)
    }

    /// Return clear tombstones only for the reconnecting client's bounded known
    /// rows. Tombstones live with retained jobs and disappear under normal
    /// retention, but reconnect cost must never scale with the full retained
    /// history (including deployments where retention is disabled).
    pub fn cleared_job_ids_by_ids(&self, job_ids: &[String]) -> JobsStoreResult<Vec<String>> {
        if job_ids.is_empty() {
            return Ok(Vec::new());
        }
        let connection = self.open_connection()?;
        let ids_json = dumps(job_ids)?;
        let mut statement = connection.prepare(
            "select jobs.id
               from json_each(?1) as requested
               join jobs on jobs.id = requested.value
              where jobs.cleared_at is not null
              order by cast(requested.key as integer)",
        )?;
        let ids = statement
            .query_map(params![ids_json], |row| row.get(0))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(JobsStoreError::from)?;
        Ok(ids)
    }

    /// Upsert the structured generation metrics for a job (epic 10402). Called
    /// by the worker on completion via `POST /api/v1/jobs/:id/metrics`. Merges
    /// with any existing row via `coalesce(excluded, existing)` so a partial
    /// second report never wipes a field a prior report set. Holds the write
    /// mutex like every other mutating method.
    pub fn upsert_generation_metrics(
        &self,
        job_id: &str,
        metrics: &GenerationMetrics,
    ) -> JobsStoreResult<()> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let now = utc_now();
        let loras_json = optional_dumps(metrics.loras.as_ref())?;
        connection.execute(
            "
            insert into generation_metrics (
                job_id, model, quant_label, quant_bits, sampler, scheduler,
                scheduler_shift, steps, guidance_scale, true_cfg_scale,
                guidance_method, use_pid, pid_target, width, height, seed,
                loras_json, load_ms, sample_ms, decode_ms, total_ms,
                peak_memory_bytes, peak_memory_pct, peak_gpu_load_pct, backend,
                image_count, source_codec, execution_representation, updated_at, veda_execution_json,
                attention_execution_json
            ) values (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14,
                ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27,
                ?28, ?29, ?30, ?31
            )
            on conflict(job_id) do update set
                model = coalesce(excluded.model, generation_metrics.model),
                quant_label = coalesce(excluded.quant_label, generation_metrics.quant_label),
                quant_bits = coalesce(excluded.quant_bits, generation_metrics.quant_bits),
                sampler = coalesce(excluded.sampler, generation_metrics.sampler),
                scheduler = coalesce(excluded.scheduler, generation_metrics.scheduler),
                scheduler_shift = coalesce(excluded.scheduler_shift, generation_metrics.scheduler_shift),
                steps = coalesce(excluded.steps, generation_metrics.steps),
                guidance_scale = coalesce(excluded.guidance_scale, generation_metrics.guidance_scale),
                true_cfg_scale = coalesce(excluded.true_cfg_scale, generation_metrics.true_cfg_scale),
                guidance_method = coalesce(excluded.guidance_method, generation_metrics.guidance_method),
                use_pid = coalesce(excluded.use_pid, generation_metrics.use_pid),
                pid_target = coalesce(excluded.pid_target, generation_metrics.pid_target),
                width = coalesce(excluded.width, generation_metrics.width),
                height = coalesce(excluded.height, generation_metrics.height),
                seed = coalesce(excluded.seed, generation_metrics.seed),
                loras_json = coalesce(excluded.loras_json, generation_metrics.loras_json),
                load_ms = coalesce(excluded.load_ms, generation_metrics.load_ms),
                sample_ms = coalesce(excluded.sample_ms, generation_metrics.sample_ms),
                decode_ms = coalesce(excluded.decode_ms, generation_metrics.decode_ms),
                total_ms = coalesce(excluded.total_ms, generation_metrics.total_ms),
                peak_memory_bytes = coalesce(excluded.peak_memory_bytes, generation_metrics.peak_memory_bytes),
                peak_memory_pct = coalesce(excluded.peak_memory_pct, generation_metrics.peak_memory_pct),
                peak_gpu_load_pct = coalesce(excluded.peak_gpu_load_pct, generation_metrics.peak_gpu_load_pct),
                backend = coalesce(excluded.backend, generation_metrics.backend),
                image_count = coalesce(excluded.image_count, generation_metrics.image_count),
                source_codec = coalesce(excluded.source_codec, generation_metrics.source_codec),
                execution_representation = coalesce(
                    excluded.execution_representation,
                    generation_metrics.execution_representation
                ),
                veda_execution_json = coalesce(excluded.veda_execution_json, generation_metrics.veda_execution_json),
                attention_execution_json = coalesce(
                    excluded.attention_execution_json,
                    generation_metrics.attention_execution_json
                ),
                updated_at = excluded.updated_at
            ",
            params![
                job_id,
                metrics.model,
                metrics.quant_label,
                metrics.quant_bits,
                metrics.sampler,
                metrics.scheduler,
                metrics.scheduler_shift.as_ref().and_then(Number::as_f64),
                metrics.steps,
                metrics.guidance_scale.as_ref().and_then(Number::as_f64),
                metrics.true_cfg_scale.as_ref().and_then(Number::as_f64),
                metrics.guidance_method,
                metrics.use_pid,
                metrics.pid_target,
                metrics.width,
                metrics.height,
                metrics.seed,
                loras_json,
                metrics.load_ms.map(sql_int),
                metrics.sample_ms.map(sql_int),
                metrics.decode_ms.map(sql_int),
                metrics.total_ms.map(sql_int),
                metrics.peak_memory_bytes.map(sql_int),
                metrics.peak_memory_pct.as_ref().and_then(Number::as_f64),
                metrics.peak_gpu_load_pct.as_ref().and_then(Number::as_f64),
                metrics.backend,
                metrics.image_count,
                metrics.source_codec,
                metrics.execution_representation,
                now,
                optional_dumps(metrics.veda_execution.as_ref())?,
                optional_dumps(metrics.attention_execution.as_ref())?,
            ],
        )?;
        Ok(())
    }

    /// Read the structured metrics for a single job (epic 10402). Returns None
    /// when the job predates metrics capture or never recorded any (e.g. an old
    /// row). Read-only — no write mutex (WAL reader isolation, see `list_jobs`).
    pub fn get_generation_metrics(
        &self,
        job_id: &str,
    ) -> JobsStoreResult<Option<GenerationMetrics>> {
        let connection = self.open_connection()?;
        let metrics = connection
            .query_row(
                "select * from generation_metrics where job_id = ?1",
                params![job_id],
                row_to_generation_metrics,
            )
            .optional()?;
        Ok(metrics)
    }

    /// Aggregate metrics feed for the comparison charts (epic 10402): every
    /// metrics row joined to its job's identity, newest first, optionally
    /// filtered by job type / model / quant. Read-only — no write mutex.
    pub fn list_generation_metrics(
        &self,
        job_type: Option<&str>,
        model: Option<&str>,
        quant_label: Option<&str>,
        limit: u32,
    ) -> JobsStoreResult<Vec<GenerationMetricsRow>> {
        let connection = self.open_connection()?;
        let limit = limit.clamp(1, 5000);
        let mut conditions: Vec<&str> = Vec::new();
        let mut bindings: Vec<Box<dyn ToSql>> = Vec::new();
        if let Some(job_type) = job_type {
            conditions.push("stats.j_type = ?");
            bindings.push(Box::new(job_type.to_owned()));
        }
        if let Some(model) = model {
            conditions.push("stats.model = ?");
            bindings.push(Box::new(model.to_owned()));
        }
        if let Some(quant_label) = quant_label {
            conditions.push("stats.quant_label = ?");
            bindings.push(Box::new(quant_label.to_owned()));
        }
        let mut sql = String::from(
            // Both `union all` branches NAME every column, in one order, rather than
            // `select m.*, j.…` / `select *` (sc-21484). `union all` matches its branches
            // POSITIONALLY and takes the result names from the first branch, so an unnamed
            // right branch is only correct while the two tables' physical column order
            // agrees. It does not on an upgraded database: `generation_metrics_history` was
            // materialized before `source_codec` / `execution_representation` existed, so
            // `ensure_column` appends them AFTER the `j_*` identity columns, while the left
            // branch produces them before. Same arity, so nothing errors — history rows
            // would just read back with `source_codec` holding `j_type` and every later
            // value shifted, breaking Generation Stats on every existing install.
            "select stats.* from (
               select m.job_id, m.model, m.quant_label, m.quant_bits, m.source_codec,
                      m.execution_representation, m.veda_execution_json, m.attention_execution_json, m.sampler, m.scheduler, m.scheduler_shift,
                      m.steps, m.image_count, m.guidance_scale, m.true_cfg_scale,
                      m.guidance_method, m.use_pid, m.pid_target, m.width, m.height, m.seed,
                      m.loras_json, m.load_ms, m.sample_ms, m.decode_ms, m.total_ms,
                      m.peak_memory_bytes, m.peak_memory_pct, m.peak_gpu_load_pct, m.backend,
                      m.updated_at, j.type as j_type, j.status as j_status,
                      j.project_id as j_project_id, j.created_at as j_created_at
                 from generation_metrics m join jobs j on j.id = m.job_id
               union all
               select job_id, model, quant_label, quant_bits, source_codec,
                      execution_representation, veda_execution_json, attention_execution_json, sampler, scheduler, scheduler_shift,
                      steps, image_count, guidance_scale, true_cfg_scale,
                      guidance_method, use_pid, pid_target, width, height, seed,
                      loras_json, load_ms, sample_ms, decode_ms, total_ms,
                      peak_memory_bytes, peak_memory_pct, peak_gpu_load_pct, backend,
                      updated_at, j_type, j_status, j_project_id, j_created_at
                 from generation_metrics_history
             ) stats",
        );
        if !conditions.is_empty() {
            sql.push_str(" where ");
            sql.push_str(&conditions.join(" and "));
        }
        sql.push_str(" order by stats.j_created_at desc limit ?");
        bindings.push(Box::new(limit));
        let mut statement = connection.prepare(&sql)?;
        let rows = statement.query_map(
            params_from_iter(bindings.iter()),
            row_to_generation_metrics_row,
        )?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Serialize cancellation with the same explicit-ID enqueue transaction used for uploads.
    /// When an upload has not finished yet, leave a terminal row at its future ID so a late
    /// multipart handler cannot enqueue it. No job can claim the row before cancellation.
    pub fn cancel_analysis_submission(
        &self,
        project_id: &str,
        request_id: &str,
    ) -> JobsStoreResult<JobSnapshot> {
        let id = crate::image_ai_analysis::submission_job_id(project_id, request_id)
            .map_err(|e| JobsStoreError::InvalidResultItem(e.to_string()))?;
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        match self.get_job_on_connection(&tx, &id) {
            Ok(job)
                if job.job_type == JobType::ImageAiAnalysis
                    && job.project_id.as_deref() == Some(project_id) => {}
            Ok(_) => return Err(JobsStoreError::NotFound("Image analysis submission".into())),
            Err(JobsStoreError::NotFound(_)) => {
                self.create_job_on_connection(
                    &tx,
                    CreateJob {
                        job_type: JobType::ImageAiAnalysis,
                        project_id: Some(project_id.into()),
                        project_name: None,
                        payload: Map::new(),
                        requested_gpu: "cpu".into(),
                        source_job_id: None,
                        duplicate_of_job_id: None,
                        attempts: 1,
                        initial_status: None,
                        memory_warning: None,
                    },
                    Some(id.clone()),
                    None,
                    false,
                )?;
            }
            Err(e) => return Err(e),
        }
        let job = self.cancel_job_on_transaction(&tx, &id)?;
        tx.commit()?;
        Ok(job)
    }

    pub fn cancel_job(&self, job_id: &str) -> JobsStoreResult<JobSnapshot> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let job = self.cancel_job_on_transaction(&transaction, job_id)?;
        transaction.commit()?;
        Ok(job)
    }

    /// Cancel an explicit set of jobs in ONE transaction, each exactly as [`Self::cancel_job`]
    /// would: a pending job goes straight to `canceled`, a worker-owned job gets a cooperative
    /// cancel request, and a terminal job is returned unchanged. Ids that name no job are
    /// skipped (a batch can race the job's retention or a typo), and duplicates are cancelled
    /// once. Snapshots come back in first-seen request order so a batch caller can publish one
    /// `job.updated` per job and a single queue refresh.
    pub fn cancel_jobs(&self, job_ids: &[String]) -> JobsStoreResult<Vec<JobSnapshot>> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut seen = std::collections::HashSet::new();
        let mut jobs = Vec::new();
        for job_id in job_ids {
            if !seen.insert(job_id.as_str()) {
                continue;
            }
            match self.cancel_job_on_transaction(&transaction, job_id) {
                Ok(job) => jobs.push(job),
                Err(JobsStoreError::NotFound(_)) => {}
                Err(error) => return Err(error),
            }
        }
        transaction.commit()?;
        Ok(jobs)
    }

    /// The one cancel transition shared by [`Self::cancel_job`] and [`Self::cancel_jobs`]; the
    /// caller owns the immediate transaction.
    fn cancel_job_on_transaction(
        &self,
        transaction: &Transaction<'_>,
        job_id: &str,
    ) -> JobsStoreResult<JobSnapshot> {
        let job = self.get_job_on_connection(transaction, job_id)?;
        if is_terminal_status(job.status.as_str()) {
            return Ok(job);
        }

        let now = utc_now();
        // A `queued` OR `pending_caption` job has no worker to acknowledge the cancel, so it
        // goes straight to terminal `canceled` here. `pending_caption` (sc-9120) shares this
        // fast path: no worker owns it, and its background caption watcher promotes only a row
        // that is STILL `pending_caption` (a race-free guarded UPDATE), so it can't resurrect a
        // just-canceled job. Any active (worker-owned) status falls to the cooperative branch
        // below that requests acknowledgement.
        if matches!(
            job.status,
            JobStatus::Queued
                | JobStatus::PendingCaption
                | JobStatus::PendingWorkflow
                | JobStatus::PendingVerification
        ) {
            transaction.execute(
                "
                update jobs
                   set status = 'canceled',
                       stage = 'canceled',
                       progress = 1,
                       cancel_requested = 1,
                       message = 'Canceled before a worker started.',
                       canceled_at = ?1,
                       completed_at = ?1,
                       updated_at = ?1
                 where id = ?2
                ",
                params![now, job_id],
            )?;
        } else {
            transaction.execute(
                "
                update jobs
                   set cancel_requested = 1,
                       message = 'Cancellation requested. Waiting for worker acknowledgement.',
                       updated_at = ?1
                 where id = ?2
                ",
                params![now, job_id],
            )?;
        }
        self.get_job_on_connection(transaction, job_id)
    }

    /// Bulk-cancel every PENDING (not-yet-worker-owned) job — the fleet analog of the
    /// `queued`/`pending_caption`/`pending_workflow` fast path in [`Self::cancel_job`] (issue: "cancel ALL
    /// pending jobs"). Optionally scoped to one project (matching the queue's project
    /// filter); omitted / `None` cancels every project's pending jobs. Each matching
    /// row goes straight to terminal `canceled` in one UPDATE — no worker owns it to
    /// acknowledge — and the updated snapshots are returned newest first so the caller
    /// can broadcast `job.updated` per job and hand the acting client the flipped
    /// cards immediately.
    ///
    /// Deliberately scoped to the API-owned pending states ([`PENDING_STATUSES`])
    /// ONLY. An active (worker-owned) job needs cooperative acknowledgement and is
    /// left untouched — cancel those one at a time via [`Self::cancel_job`] so the owning
    /// worker self-terminates; already-terminal jobs never match either. The
    /// `pending_caption` guarded promotion (sc-9120) only ever advances a row that is
    /// STILL `pending_caption`, so flipping it to `canceled` here can't be resurrected
    /// — same race-free reasoning as the single-job fast path.
    pub fn cancel_pending_jobs(
        &self,
        project_id: Option<&str>,
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;

        // Collect the ids first (scoped so the borrowed statement drops before the
        // UPDATE runs on the same transaction), mirroring `clear_terminal_jobs`.
        let filter = pending_jobs_filter_sql(project_id.is_some());
        let select_sql = format!("select id from jobs where {filter} order by created_at desc");
        let mut bindings: Vec<Box<dyn ToSql>> = Vec::new();
        if let Some(project_id) = project_id {
            bindings.push(Box::new(project_id.to_owned()));
        }
        let pending_ids: Vec<String> = {
            let mut statement = transaction.prepare(&select_sql)?;
            let rows = statement.query_map(params_from_iter(bindings.iter()), |row| {
                row.get::<_, String>(0)
            })?;
            let mut ids = Vec::new();
            for row in rows {
                ids.push(row?);
            }
            ids
        };

        if !pending_ids.is_empty() {
            let now = utc_now();
            // Same terminal transition as the `cancel_job` fast path (lines above),
            // applied set-wide. The `status in (...)` guard is re-checked inside the
            // UPDATE so a row that just left the pending stage under a concurrent
            // writer is skipped rather than clobbered.
            let update_sql = format!(
                "
                update jobs
                   set status = 'canceled',
                       stage = 'canceled',
                       progress = 1,
                       cancel_requested = 1,
                       message = 'Canceled before a worker started.',
                       canceled_at = ?,
                       completed_at = ?,
                       updated_at = ?
                 where {filter}
                "
            );
            let mut update_bindings: Vec<Box<dyn ToSql>> =
                vec![Box::new(now.clone()), Box::new(now.clone()), Box::new(now)];
            if let Some(project_id) = project_id {
                update_bindings.push(Box::new(project_id.to_owned()));
            }
            transaction.execute(&update_sql, params_from_iter(update_bindings.iter()))?;
        }

        // Re-read the updated snapshots (newest first) so callers broadcast the real
        // post-cancel state, not the stale pre-update rows.
        let canceled = self.jobs_by_ids(&transaction, &pending_ids)?;
        transaction.commit()?;
        Ok(canceled)
    }

    /// Move selected not-yet-started jobs to the front of the worker queue.
    ///
    /// Ranks are monotonic rather than a boolean priority flag: every invocation really does
    /// "jump to top" relative to earlier automatic or manual promotions. The selected jobs keep
    /// their current scheduling order as a group. Active and terminal jobs are ignored under the
    /// same transaction, so a stale Queue-screen selection can never interrupt worker-owned work.
    pub fn prioritize_jobs(&self, job_ids: &[String]) -> JobsStoreResult<Vec<JobSnapshot>> {
        if job_ids.is_empty() {
            return Ok(Vec::new());
        }

        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let ids_json = dumps(job_ids)?;
        let pending = pending_statuses_sql();
        let mut statement = transaction.prepare(&format!(
            "
            select * from jobs
             where id in (select distinct value from json_each(?1))
               and status in ({pending})
             order by queue_rank desc, created_at asc, id asc
            "
        ))?;
        let selected = collect_jobs(statement.query_map(params![ids_json], row_to_job)?)?;
        drop(statement);
        if selected.is_empty() {
            transaction.commit()?;
            return Ok(Vec::new());
        }

        let current_max =
            transaction.query_row("select coalesce(max(queue_rank), 0) from jobs", [], |row| {
                row.get::<_, i64>(0)
            })?;
        let now = utc_now();
        let selected_count = i64::try_from(selected.len()).unwrap_or(i64::MAX);
        for (index, job) in selected.iter().enumerate() {
            let offset = selected_count.saturating_sub(i64::try_from(index).unwrap_or(i64::MAX));
            let queue_rank = current_max.saturating_add(offset);
            transaction.execute(
                &format!(
                    "update jobs
                        set queue_rank = ?1,
                            updated_at = ?2
                      where id = ?3 and status in ({pending})"
                ),
                params![queue_rank, now, job.id],
            )?;
        }

        let prioritized_ids = selected
            .iter()
            .map(|job| job.id.clone())
            .collect::<Vec<_>>();
        let prioritized = self.jobs_by_ids(&transaction, &prioritized_ids)?;
        transaction.commit()?;
        Ok(prioritized)
    }

    pub fn retry_job(&self, job_id: &str, request: RetryJob) -> JobsStoreResult<JobSnapshot> {
        self.retry_job_with_model_provenance(job_id, request, None)
    }

    /// Replay with a freshly server-canonical source binding in the same enqueue transaction.
    pub fn retry_job_with_model_provenance(
        &self,
        job_id: &str,
        request: RetryJob,
        provenance: Option<&Value>,
    ) -> JobsStoreResult<JobSnapshot> {
        self.retry_job_with_download_binding(job_id, request, provenance, None)
    }

    pub fn retry_job_with_download_binding(
        &self,
        job_id: &str,
        request: RetryJob,
        provenance: Option<&Value>,
        binding: Option<&Value>,
    ) -> JobsStoreResult<JobSnapshot> {
        self.retry_job_with_portable_binding(job_id, request, provenance, binding, None)
    }

    pub fn retry_job_with_portable_binding(
        &self,
        job_id: &str,
        request: RetryJob,
        provenance: Option<&Value>,
        download_binding: Option<&Value>,
        portable_binding: Option<&Value>,
    ) -> JobsStoreResult<JobSnapshot> {
        self.retry_job_with_admission(
            job_id,
            request,
            provenance,
            download_binding,
            portable_binding,
            None,
        )
    }

    /// The native solver owns compatibility of individual checkpoints. The store owns which
    /// revision can launch that solver against a project workspace.
    fn prepare_long_video_retry(
        &self,
        connection: &Connection,
        job: &JobSnapshot,
        payload: &mut JsonObject,
    ) -> JobsStoreResult<u32> {
        use crate::project_store::{LONG_VIDEO_REVISION_KEY, LONG_VIDEO_RUN_ID_KEY};

        let Some(run_id) = job
            .payload
            .get(LONG_VIDEO_RUN_ID_KEY)
            .and_then(Value::as_str)
        else {
            return Ok(job.attempts + 1);
        };
        if !is_terminal_status(job.status.as_str())
            || self.progress_side_effects_pending_on_connection(connection, &job.id)?
        {
            return Err(JobsStoreError::InvalidResultItem(
                "Wait for the current long video revision to finish or cancel it before retrying."
                    .to_owned(),
            ));
        }
        if job.status == JobStatus::Completed {
            bind_fresh_long_video_workspace(payload)?;
            return Ok(1);
        }
        let latest: String = connection.query_row(
            "select id from jobs where project_id = ?1 and type = ?2 and \
             json_extract(payload_json, '$.longVideoRunId') = ?3 order by rowid desc limit 1",
            params![job.project_id, job.job_type.as_str(), run_id],
            |row| row.get(0),
        )?;
        if latest != job.id {
            return Err(JobsStoreError::InvalidResultItem(
                "This long video revision was superseded. Resume its latest revision.".to_owned(),
            ));
        }
        payload.insert(LONG_VIDEO_RUN_ID_KEY.to_owned(), serde_json::json!(run_id));
        let revision = job
            .payload
            .get(LONG_VIDEO_REVISION_KEY)
            .and_then(Value::as_u64)
            .unwrap_or(1);
        payload.insert(
            LONG_VIDEO_REVISION_KEY.to_owned(),
            serde_json::json!(revision.saturating_add(1)),
        );
        let reviewed = job.status == JobStatus::Interrupted
            && job
                .result
                .get("longVideo")
                .and_then(|result| result.get("status"))
                .and_then(Value::as_str)
                == Some("paused");
        Ok(if reviewed { 1 } else { job.attempts + 1 })
    }

    /// [`Self::retry_job_with_portable_binding`], created in `initial_status`: `None` (claimable)
    /// or `PendingVerification` while the API still verifies the model files the retry binds
    /// (SW-7527). A pending retry carries the frozen binding it replays, or none when the
    /// verification will capture a fresh one.
    pub fn retry_job_with_admission(
        &self,
        job_id: &str,
        request: RetryJob,
        provenance: Option<&Value>,
        download_binding: Option<&Value>,
        portable_binding: Option<&Value>,
        initial_status: Option<JobStatus>,
    ) -> JobsStoreResult<JobSnapshot> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        let previous_binding = Self::read_portable_binding(&transaction, job_id)?;
        let mut exact_replay: Option<(String, String)> = transaction
            .query_row(
                "select exact_replay_expected_json, exact_replay_payload_sha256
                   from jobs where id = ?1 and exact_replay_expected_json is not null",
                params![job_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let same_source = !request.payload_changes.contains_key("model")
            && !request.payload_changes.contains_key("modelManifestEntry");
        let source_provenance = provenance.cloned().or_else(|| {
            same_source
                .then(|| {
                    job.extra
                        .get(crate::model_artifacts::provenance::MODEL_PROVENANCE_KEY)
                        .cloned()
                })
                .flatten()
        });
        let mut payload = job.payload.clone();
        payload.extend(request.payload_changes);
        if let Some((_, expected_payload_sha256)) = &exact_replay {
            if crate::execution_receipt::json_sha256(&Value::Object(payload.clone()))?
                != *expected_payload_sha256
            {
                return Err(JobsStoreError::ReplayUnavailable(
                    crate::execution_receipt::ReplayUnavailable::new(
                        "replay_payload_changed",
                        "payload",
                    ),
                ));
            }
        }
        let attempts = self.prepare_long_video_retry(&transaction, &job, &mut payload)?;
        if attempts > MAX_JOB_ATTEMPTS {
            return Err(JobsStoreError::RetryLimit {
                max_attempts: MAX_JOB_ATTEMPTS,
            });
        }
        if let Some((_, expected_payload_sha256)) = &mut exact_replay {
            *expected_payload_sha256 =
                crate::execution_receipt::json_sha256(&Value::Object(payload.clone()))?;
        }
        if let Some(binding) = download_binding {
            if !download_binding_matches_payload(binding, &payload) {
                return Err(JobsStoreError::InvalidStatus(
                    "Download binding changed during replay".to_owned(),
                ));
            }
        }
        if previous_binding.is_some()
            && previous_binding.as_ref() != portable_binding
            && (exact_replay.is_some()
                || !matches_fixed_source_precision_upgrade(
                    &job.job_type,
                    &payload,
                    previous_binding.as_ref(),
                    portable_binding,
                ))
        {
            return Err(if exact_replay.is_some() {
                JobsStoreError::ReplayUnavailable(crate::execution_receipt::ReplayUnavailable::new(
                    "source_route_changed",
                    "source",
                ))
            } else {
                JobsStoreError::InvalidStatus(
                    "Portable model identity changed during retry".to_owned(),
                )
            });
        }
        let job = self.create_job_on_connection(
            &transaction,
            CreateJob {
                job_type: job.job_type,
                project_id: job.project_id,
                project_name: job.project_name,
                payload,
                requested_gpu: job.requested_gpu,
                source_job_id: Some(job.id),
                duplicate_of_job_id: None,
                attempts,
                // A retry re-enters the queue claimable: its payload is whatever the original
                // ran with (already caption-rewritten if it was an Ideogram auto-caption job),
                // so it never re-enters `pending_caption` (sc-9120). It waits only while its
                // model files are verified (SW-7527).
                initial_status,
                memory_warning: None,
            },
            None,
            source_provenance.as_ref(),
            false,
        )?;
        Self::write_download_binding(&transaction, &job.id, download_binding)?;
        Self::write_portable_binding(&transaction, &job.id, portable_binding)?;
        if let Some((expected_json, expected_payload_sha256)) = exact_replay {
            transaction.execute(
                "update jobs set exact_replay_expected_json = ?1,
                                 exact_replay_payload_sha256 = ?2 where id = ?3",
                params![expected_json, expected_payload_sha256, job.id],
            )?;
        }
        transaction.commit()?;
        Ok(job)
    }

    pub fn duplicate_job(
        &self,
        job_id: &str,
        request: DuplicateJob,
    ) -> JobsStoreResult<JobSnapshot> {
        self.duplicate_job_with_options(None, job_id, request, None)
    }

    /// Duplicate with source authority from canonical admission, never from payload metadata.
    pub fn duplicate_job_with_model_provenance(
        &self,
        job_id: &str,
        request: DuplicateJob,
        provenance: Option<&Value>,
    ) -> JobsStoreResult<JobSnapshot> {
        self.duplicate_job_with_options(None, job_id, request, provenance)
    }

    /// Duplicate under a preallocated id when the copied product plan must reference its own new
    /// job id before it becomes claimable, just like `create_job_with_id` at initial submission.
    pub fn duplicate_job_with_id(
        &self,
        id: String,
        job_id: &str,
        request: DuplicateJob,
    ) -> JobsStoreResult<JobSnapshot> {
        self.duplicate_job_with_options(Some(id), job_id, request, None)
    }

    /// The general duplicate: an optional preallocated id (see [`Self::duplicate_job_with_id`])
    /// and optional source authority from canonical admission (see
    /// [`Self::duplicate_job_with_model_provenance`]).
    pub fn duplicate_job_with_options(
        &self,
        id: Option<String>,
        job_id: &str,
        request: DuplicateJob,
        provenance: Option<&Value>,
    ) -> JobsStoreResult<JobSnapshot> {
        self.duplicate_job_with_download_binding(id, job_id, request, provenance, None)
    }

    pub fn duplicate_job_with_download_binding(
        &self,
        id: Option<String>,
        job_id: &str,
        request: DuplicateJob,
        provenance: Option<&Value>,
        binding: Option<&Value>,
    ) -> JobsStoreResult<JobSnapshot> {
        self.duplicate_job_with_portable_binding(
            id,
            job_id,
            request,
            provenance,
            binding,
            DuplicatePortableBinding {
                binding: None,
                allow_rebind: false,
                initial_status: None,
            },
        )
    }

    pub fn duplicate_job_with_portable_binding(
        &self,
        id: Option<String>,
        job_id: &str,
        request: DuplicateJob,
        provenance: Option<&Value>,
        download_binding: Option<&Value>,
        portable: DuplicatePortableBinding<'_>,
    ) -> JobsStoreResult<JobSnapshot> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        let previous_binding = Self::read_portable_binding(&transaction, job_id)?;
        let same_source = !request.payload_changes.contains_key("model")
            && !request.payload_changes.contains_key("modelManifestEntry");
        let source_provenance = provenance.cloned().or_else(|| {
            same_source
                .then(|| {
                    job.extra
                        .get(crate::model_artifacts::provenance::MODEL_PROVENANCE_KEY)
                        .cloned()
                })
                .flatten()
        });
        let mut payload = job.payload;
        payload.extend(request.payload_changes);
        if payload.contains_key(crate::project_store::LONG_VIDEO_RUN_ID_KEY) {
            bind_fresh_long_video_workspace(&mut payload)?;
        }
        if let Some(binding) = download_binding {
            if !download_binding_matches_payload(binding, &payload) {
                return Err(JobsStoreError::InvalidStatus(
                    "Download binding changed during replay".to_owned(),
                ));
            }
        }
        // A rebind whose fresh binding is still being verified (SW-7527) carries none yet. The API
        // took this path only because the authored choices changed; the binding it captures from
        // them is written when the duplicate is promoted out of `pending_verification`.
        let rebind_pending = portable.allow_rebind
            && portable.binding.is_none()
            && portable.initial_status == Some(JobStatus::PendingVerification);
        if !portable.allow_rebind
            && previous_binding.is_some()
            && previous_binding.as_ref() != portable.binding
            && !matches_fixed_source_precision_upgrade(
                &job.job_type,
                &payload,
                previous_binding.as_ref(),
                portable.binding,
            )
        {
            return Err(JobsStoreError::InvalidStatus(
                "Portable model identity changed during duplicate".to_owned(),
            ));
        }
        if portable.allow_rebind
            && !rebind_pending
            && !matches!(
                (previous_binding.as_ref(), portable.binding),
                (Some(previous), Some(next))
                    if previous.get("authoredOptions") != next.get("authoredOptions")
            )
        {
            return Err(JobsStoreError::InvalidStatus(
                "Portable source rebind requires changed authored choices".to_owned(),
            ));
        }
        // A duplicated YuE2 job is a new take with its own run directory (sc-22999).
        crate::yue2_score::jobs::refresh_block_for_duplicate(&mut payload);
        let job = self.create_job_on_connection(
            &transaction,
            CreateJob {
                job_type: job.job_type,
                project_id: job.project_id,
                project_name: job.project_name,
                payload,
                requested_gpu: request.requested_gpu.unwrap_or(job.requested_gpu),
                source_job_id: None,
                duplicate_of_job_id: Some(job.id),
                attempts: 1,
                // A duplicate copies the (already-rewritten) payload and re-enters the queue
                // claimable — never `pending_caption` (sc-9120) — once its model files are
                // verified (SW-7527).
                initial_status: portable.initial_status,
                memory_warning: None,
            },
            id,
            source_provenance.as_ref(),
            false,
        )?;
        Self::write_download_binding(&transaction, &job.id, download_binding)?;
        Self::write_portable_binding(&transaction, &job.id, portable.binding)?;
        transaction.commit()?;
        Ok(job)
    }

    /// Soft-hide every terminal (completed / failed / canceled / interrupted) job
    /// from the operator's queue, optionally scoped to one project (sc-12231,
    /// issue #1556 — "clear completed items from the queue"). Stamps `cleared_at`
    /// on the matching rows so `list_jobs` and `queue_summary` drop them, and
    /// returns the cleared ids (newest first) so the caller can prune them from
    /// live client state.
    ///
    /// The rows are deliberately KEPT, not deleted: the Generation Stats feed
    /// (`list_generation_metrics`, epic 10402) inner-joins `generation_metrics`
    /// to `jobs`, so a hard delete would silently wipe those runs from the stats
    /// charts and orphan the metrics rows. Generated assets live in the project
    /// store independently, so clearing a job never removes its outputs.
    /// Already-cleared rows and still-active jobs are left untouched.
    pub fn clear_terminal_jobs(&self, project_id: Option<&str>) -> JobsStoreResult<Vec<String>> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;

        // Collect the ids first so the caller can prune exactly what was cleared
        // (the set can exceed the client's visible cap). Scoped so the borrowed
        // statement is dropped before the UPDATE runs on the same transaction.
        let filter = uncleared_terminal_jobs_filter_sql(project_id.is_some());
        let select_sql = format!("select id from jobs where {filter} order by created_at desc");
        let mut bindings: Vec<Box<dyn ToSql>> = Vec::new();
        if let Some(project_id) = project_id {
            bindings.push(Box::new(project_id.to_owned()));
        }
        let cleared_ids: Vec<String> = {
            let mut statement = transaction.prepare(&select_sql)?;
            let rows = statement.query_map(params_from_iter(bindings.iter()), |row| {
                row.get::<_, String>(0)
            })?;
            let mut ids = Vec::new();
            for row in rows {
                ids.push(row?);
            }
            ids
        };

        if !cleared_ids.is_empty() {
            let now = utc_now();
            let update_sql = format!("update jobs set cleared_at = ? where {filter}");
            let mut update_bindings: Vec<Box<dyn ToSql>> = vec![Box::new(now)];
            if let Some(project_id) = project_id {
                update_bindings.push(Box::new(project_id.to_owned()));
            }
            transaction.execute(&update_sql, params_from_iter(update_bindings.iter()))?;
        }
        transaction.commit()?;
        Ok(cleared_ids)
    }

    /// Soft-hide a single terminal job from the queue (sc-12231, issue #1556) —
    /// the per-card "×" dismiss, the individual-item twin of
    /// [`Self::clear_terminal_jobs`]. Stamps `cleared_at` so the row drops out of
    /// `list_jobs` / `queue_summary` while staying in the table for Generation
    /// Stats, and returns the updated snapshot.
    ///
    /// Only a TERMINAL job can be cleared: an active job would keep emitting
    /// progress and be re-added to the client's queue on the next SSE tick, and
    /// "clear" means tidying finished work — cancel an in-flight job instead. A
    /// non-terminal job is rejected with [`JobsStoreError::InvalidStatus`] (400);
    /// an already-cleared job is idempotent (the guarded UPDATE no-ops).
    pub fn clear_job(&self, job_id: &str) -> JobsStoreResult<JobSnapshot> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        if !is_terminal_status(job.status.as_str()) {
            return Err(JobsStoreError::InvalidStatus(format!(
                "job {job_id} is {} — only completed, failed, canceled, or interrupted jobs can be cleared",
                job.status.as_str()
            )));
        }
        transaction.execute(
            "update jobs set cleared_at = ?1 where id = ?2 and cleared_at is null",
            params![utc_now(), job_id],
        )?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        transaction.commit()?;
        Ok(job)
    }

    /// Permanently remove a saved LoRA run (see `SAVED_LORA_RUN_SQL`) from `project_id`'s saved
    /// runs, and clear it from the queue. There is no undo: the run is never listed, continued
    /// from the list, or retained as saved work again, and retention later purges its row like
    /// any other queue history. Its files (an exported LoRA, recovery checkpoints) are untouched;
    /// a registered LoRA stays in the library. A job that is not a saved run of that project is
    /// [`JobsStoreError::NotFound`], so a second removal is a 404 rather than a silent no-op.
    pub fn remove_saved_lora_run(&self, project_id: &str, job_id: &str) -> JobsStoreResult<()> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = utc_now();
        let removed = transaction.execute(
            &format!(
                "update jobs set history_removed_at = ?1, cleared_at = coalesce(cleared_at, ?1)                  where id = ?2 and project_id = ?3 and ({SAVED_LORA_RUN_SQL})"
            ),
            params![now, job_id, project_id],
        )?;
        if removed == 0 {
            return Err(JobsStoreError::NotFound(job_id.to_owned()));
        }
        transaction.commit()?;
        Ok(())
    }

    pub fn register_worker(&self, request: RegisterWorker) -> JobsStoreResult<WorkerSnapshot> {
        self.register_worker_with_platform(request, None)
    }

    pub fn register_worker_with_platform(
        &self,
        request: RegisterWorker,
        platform: Option<&str>,
    ) -> JobsStoreResult<WorkerSnapshot> {
        self.register_worker_with_portable_sources(request, platform, None)
    }

    pub fn register_worker_with_portable_sources(
        &self,
        request: RegisterWorker,
        platform: Option<&str>,
        portable_source_claims: Option<&[PortableSourceClaim]>,
    ) -> JobsStoreResult<WorkerSnapshot> {
        let portable_source_claims = portable_source_claims.unwrap_or(&[]);
        validate_portable_source_claims(portable_source_claims)
            .map_err(|error| JobsStoreError::InvalidStatus(error.to_string()))?;
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = utc_now();
        transaction.execute(
            "
            insert into workers (
              id, gpu_id, gpu_name, status, current_job_id, capabilities_json,
              loaded_models_json, utilization_json, platform,
              source_proof_authenticated,
              registered_at, last_seen_at
            ) values (?1, ?2, ?3, 'idle', null, ?4, ?5, ?6, ?7, 0, ?8, ?8)
            on conflict(id) do update set
              gpu_id = excluded.gpu_id,
              gpu_name = excluded.gpu_name,
              status = case when workers.current_job_id is null then 'idle' else workers.status end,
              -- A registration is the worker re-advertising what it can serve, so it also
              -- retires any previous unhealthy reason (sc-16260): the recovery path re-registers
              -- with the full capability set, and leaving the old remedy behind would tell an
              -- operator to fix a host that is already fixed. An unhealthy worker re-asserts its
              -- reason on the very next heartbeat, and its capabilities are withheld at
              -- registration either way, so nothing routes to it during the gap.
              status_reason = null,
              capabilities_json = excluded.capabilities_json,
              loaded_models_json = excluded.loaded_models_json,
              utilization_json = excluded.utilization_json,
              platform = excluded.platform,
              source_proof_authenticated = 0,
              last_seen_at = excluded.last_seen_at
            ",
            params![
                request.worker_id,
                request.gpu_id,
                request.gpu_name,
                dumps(&request.capabilities)?,
                dumps(&request.loaded_models)?,
                optional_dumps(request.utilization.as_ref())?,
                platform,
                now,
            ],
        )?;
        put_worker_source_claims(
            &transaction,
            &request.worker_id,
            &dumps(portable_source_claims)?,
        )?;
        let worker = self.get_worker_on_connection(&transaction, &request.worker_id)?;
        transaction.commit()?;
        Ok(worker)
    }

    /// This flag is process-local authentication evidence for routing decisions, never a worker
    /// assertion. The API clears it on startup and sets it only after verifying the derived key.
    pub fn set_worker_source_proof_authenticated(
        &self,
        worker_id: &str,
        authenticated: bool,
    ) -> JobsStoreResult<()> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        connection.execute(
            "update workers set source_proof_authenticated = ?2 where id = ?1",
            params![worker_id, i64::from(authenticated)],
        )?;
        Ok(())
    }

    pub fn clear_worker_source_proof_authentication(&self) -> JobsStoreResult<()> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        connection.execute("update workers set source_proof_authenticated = 0", [])?;
        Ok(())
    }

    pub fn heartbeat_worker(
        &self,
        request: WorkerHeartbeat,
    ) -> JobsStoreResult<WorkerHeartbeatOutcome> {
        self.heartbeat_worker_with_portable_sources(request, None)
    }

    pub fn heartbeat_worker_with_portable_sources(
        &self,
        request: WorkerHeartbeat,
        portable_source_claims: Option<&[PortableSourceClaim]>,
    ) -> JobsStoreResult<WorkerHeartbeatOutcome> {
        if let Some(claims) = portable_source_claims {
            validate_portable_source_claims(claims)
                .map_err(|error| JobsStoreError::InvalidStatus(error.to_string()))?;
        }
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let worker = self.get_worker_on_connection(&transaction, &request.worker_id)?;
        let going_offline = request.status == WorkerStatus::Offline;
        // A row's claims are dropped when it goes offline (stale sweep, startup recovery, worker
        // termination). A worker that comes back with a heartbeat that omits its claims (it
        // already acknowledged them to us) would otherwise be revived with none, and every
        // portable route would stop seeing its local sources. Refuse before writing anything; the
        // worker answers this code by republishing its full inventory in the same heartbeat.
        if portable_source_claims.is_none() && !going_offline {
            let claims_dropped = !worker_has_source_claims(&transaction, &request.worker_id)?;
            if claims_dropped {
                return Err(JobsStoreError::PortableSourceClaimsRequired {
                    worker_id: request.worker_id,
                });
            }
        }
        let now = utc_now();
        // Reported to the caller so it can publish `job.updated` for the job this
        // heartbeat terminated (sc-18182).
        let mut interrupted_job = None;
        if request.current_job_id.is_none() {
            if let Some(previous_job_id) = worker.current_job_id {
                let previous_job = self.get_job_on_connection(&transaction, &previous_job_id)?;
                // Only interrupt a worker's previous active job on an idle heartbeat
                // if that job has already heartbeated at least once. A job that was
                // *just* claimed (no heartbeat yet) may be one another incarnation of
                // the same worker_id claimed microseconds ago — an idle heartbeat
                // racing the claim must not kill it. The time-based stale sweep still
                // reclaims a job abandoned before its first heartbeat.
                if is_active_status(previous_job.status.as_str())
                    && previous_job.last_heartbeat_at.is_some()
                {
                    transaction.execute(
                        "
                        update jobs
                           set status = 'interrupted',
                               stage = 'interrupted',
                               message = 'Job was interrupted after its worker restarted.',
                               error = 'Worker heartbeat no longer referenced the active job.',
                               completed_at = ?1,
                               updated_at = ?1,
                               worker_id = null,
                               attempt_token = null
                         where id = ?2
                        ",
                        params![now, previous_job_id],
                    )?;
                    interrupted_job =
                        Some(self.get_job_on_connection(&transaction, &previous_job_id)?);
                }
            }
        }
        transaction.execute(
            "
            update workers
               set status = ?1,
                   current_job_id = ?2,
                   loaded_models_json = ?3,
                   utilization_json = ?4,
                   status_reason = ?5,
                   last_seen_at = ?6
             where id = ?7
            ",
            params![
                request.status.as_str(),
                request.current_job_id,
                dumps(&request.loaded_models)?,
                optional_dumps(request.utilization.as_ref())?,
                // Written unconditionally, so a worker that recovers clears its own reason on the
                // very next heartbeat rather than carrying a stale remedy for a fixed host
                // (sc-16260 AC 4). `None` on every non-unhealthy heartbeat.
                request.status_reason,
                now,
                request.worker_id,
            ],
        )?;
        // A graceful `offline` heartbeat drops the claims like every other path that takes a
        // worker offline (`workers_offline_drops_source_claims`); otherwise only a heartbeat that
        // carries claims writes them.
        if let Some(claims) = portable_source_claims.filter(|_| !going_offline) {
            put_worker_source_claims(&transaction, &request.worker_id, &dumps(claims)?)?;
        }
        if let Some(job_id) = request.current_job_id {
            // Verify ownership before letting a heartbeat refresh the job's
            // liveness timestamps (sc-8873 / F-071). The progress path was
            // hardened this way in sc-4172, but the heartbeat wasn't: a stale
            // worker still heartbeating an old `current_job_id` it no longer
            // owns (the job was swept to `interrupted` — worker_id cleared — or
            // reclaimed by another worker) would keep bumping last_heartbeat_at,
            // masking the job as alive and blocking the time-based stale sweep
            // from ever reclaiming it. Scoping the UPDATE to the reporting
            // worker's own rows means a non-owning heartbeat is a silent no-op.
            transaction.execute(
                "update jobs set last_heartbeat_at = ?1, updated_at = ?1 \
                 where id = ?2 and worker_id = ?3",
                params![now, job_id, request.worker_id],
            )?;
        }
        let worker = self.get_worker_on_connection(&transaction, &request.worker_id)?;
        transaction.commit()?;
        Ok(WorkerHeartbeatOutcome {
            worker,
            interrupted_job,
        })
    }

    /// Authenticated registrations may advertise logical, exact-byte source claims. This private
    /// view is used only during admission; stale or unhealthy workers cannot establish authority.
    pub fn portable_source_claims_for_route(
        &self,
        backend: &str,
        platform: &str,
        requested_gpu: &str,
        worker_timeout_seconds: u64,
    ) -> JobsStoreResult<Vec<PortableSourceClaim>> {
        Ok(self
            .portable_source_claim_sets_for_route_with_facts(
                backend,
                platform,
                requested_gpu,
                worker_timeout_seconds,
                None,
            )?
            .into_iter()
            .flat_map(|(_, claims)| claims.as_ref().clone())
            .collect())
    }

    /// Keep each authenticated worker's private claims together so replay can prove one eligible
    /// worker has the entire frozen local digest closure before enqueue.
    pub fn portable_source_claim_sets_for_route(
        &self,
        backend: &str,
        platform: &str,
        requested_gpu: &str,
        worker_timeout_seconds: u64,
    ) -> JobsStoreResult<Vec<Vec<PortableSourceClaim>>> {
        Ok(self
            .portable_source_claim_sets_for_route_with_facts(
                backend,
                platform,
                requested_gpu,
                worker_timeout_seconds,
                None,
            )?
            .into_iter()
            .map(|(_, claims)| claims.as_ref().clone())
            .collect())
    }

    /// Replay availability must use the same capability and payload gates as claim selection.
    pub fn portable_source_claim_sets_for_job_route(
        &self,
        backend: &str,
        platform: &str,
        requested_gpu: &str,
        worker_timeout_seconds: u64,
        job_type: &JobType,
        payload: &Map<String, Value>,
    ) -> JobsStoreResult<Vec<PortableClaimSet>> {
        let facts = ClaimRoutingFacts::from_parts(job_type, payload);
        Ok(self
            .portable_source_claim_sets_for_route_with_facts(
                backend,
                platform,
                requested_gpu,
                worker_timeout_seconds,
                Some(&facts),
            )?
            .into_iter()
            .map(|(_, claims)| claims)
            .collect())
    }

    /// The ids of the workers whose claim sets [`Self::portable_source_claim_sets_for_job_route`]
    /// would return, without reading or parsing any claim set. Request-time source proof keeps
    /// worker identity (claims from two hosts must not jointly satisfy a closure) but matches
    /// against this process's authenticated in-memory claims, so it only needs to know WHICH
    /// workers could serve the route; their stored claims are MBs of JSON each.
    pub fn portable_source_claim_worker_ids_for_job_route(
        &self,
        backend: &str,
        platform: &str,
        requested_gpu: &str,
        worker_timeout_seconds: u64,
        job_type: &JobType,
        payload: &Map<String, Value>,
    ) -> JobsStoreResult<Vec<String>> {
        let facts = ClaimRoutingFacts::from_parts(job_type, payload);
        let connection = self.open_connection()?;
        let workers = portable_claim_route_workers(
            &connection,
            backend,
            platform,
            requested_gpu,
            worker_timeout_seconds,
            Some(&facts),
        )?;
        let mut ids = Vec::new();
        for worker in workers {
            if worker_has_source_claims(&connection, &worker.id)? {
                ids.push(worker.id);
            }
        }
        Ok(ids)
    }

    fn portable_source_claim_sets_for_route_with_facts(
        &self,
        backend: &str,
        platform: &str,
        requested_gpu: &str,
        worker_timeout_seconds: u64,
        facts: Option<&ClaimRoutingFacts>,
    ) -> JobsStoreResult<Vec<(String, PortableClaimSet)>> {
        let mut connection = self.open_connection()?;
        // One read snapshot, so a claim set is always cached under the token it was written with.
        let connection = connection.transaction()?;
        let workers = portable_claim_route_workers(
            &connection,
            backend,
            platform,
            requested_gpu,
            worker_timeout_seconds,
            facts,
        )?;
        let mut claims = Vec::new();
        for worker in workers {
            if let Some(worker_claims) = self.worker_claim_set(&connection, &worker.id)? {
                claims.push((worker.id, worker_claims));
            }
        }
        Ok(claims)
    }

    /// The claim set `worker_id` last published, or `None` when it holds none (never published,
    /// or dropped when the worker went offline). A parsed set is reused until the worker's
    /// `worker_claim_versions` token changes, so admission and every claim poll pay for the
    /// multi-MB parse once per published inventory rather than once per call. Read the token and
    /// the text on the same connection (one snapshot), so a set is always cached under the token
    /// it was written with.
    fn worker_claim_set(
        &self,
        connection: &Connection,
        worker_id: &str,
    ) -> JobsStoreResult<Option<PortableClaimSet>> {
        let Some(token) = connection
            .query_row(
                "select v.token from worker_source_claims c
                   left join worker_claim_versions v on v.worker_id = c.worker_id
                  where c.worker_id = ?1",
                params![worker_id],
                |row| row.get::<_, Option<Vec<u8>>>(0),
            )
            .optional()?
        else {
            return Ok(None);
        };
        let cached = token.as_ref().and_then(|token| {
            self.portable_claim_cache
                .lock()
                .get(worker_id)
                .filter(|(cached_token, _)| cached_token == token)
                .map(|(_, claims)| claims.clone())
        });
        if cached.is_some() {
            return Ok(cached);
        }
        let raw: String = connection.query_row(
            "select claims_json from worker_source_claims where worker_id = ?1",
            params![worker_id],
            |row| row.get(0),
        )?;
        let worker_claims: Vec<PortableSourceClaim> = serde_json::from_str(&raw)?;
        validate_portable_source_claims(&worker_claims)
            .map_err(|error| JobsStoreError::InvalidStatus(error.to_string()))?;
        self.portable_claim_parses
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let worker_claims = PortableClaimSet::new(worker_claims);
        if let Some(token) = token {
            let mut cache = self.portable_claim_cache.lock();
            // Worker incarnations are not reused, so drop the dead ones wholesale
            // rather than growing with every app launch.
            if cache.len() >= PORTABLE_CLAIM_CACHE_MAX_WORKERS {
                cache.clear();
            }
            cache.insert(worker_id.to_owned(), (token, worker_claims.clone()));
        }
        Ok(Some(worker_claims))
    }

    /// How many worker claim sets admission has parsed (rather than reused) so far.
    pub fn portable_claim_parses(&self) -> u64 {
        self.portable_claim_parses
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn mark_stale_workers_interrupted(
        &self,
        timeout_seconds: u64,
    ) -> JobsStoreResult<StaleSweep> {
        let now = now_unix_seconds();
        let timeout = i64::try_from(timeout_seconds.max(1)).unwrap_or(i64::MAX);
        let cutoff = format_unix_seconds(now.saturating_sub(timeout));
        let now_text = format_unix_seconds(now);
        // Look before locking. A worker found fresh here that goes stale before the next sweep
        // is caught by that sweep; one found stale is re-read under the write lock below.
        if !self.any_worker_stale(&cutoff)? {
            return Ok(StaleSweep {
                workers: Vec::new(),
                jobs: Vec::new(),
            });
        }
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut statement = transaction.prepare(&format!(
            "
            select {WORKER_SNAPSHOT_COLUMNS} from workers
             where status != 'offline'
               and last_seen_at < ?1
            "
        ))?;
        let stale_workers = collect_workers(statement.query_map(params![cutoff], row_to_worker)?)?;
        if stale_workers.is_empty() {
            return Ok(StaleSweep {
                workers: Vec::new(),
                jobs: Vec::new(),
            });
        }

        let worker_ids = stale_workers
            .iter()
            .map(|worker| worker.id.clone())
            .collect::<Vec<_>>();
        drop(statement);
        let active_jobs = self.active_jobs_for_workers(&transaction, &worker_ids)?;
        // A worker last seen before this API process started never heartbeated to it: the app
        // (API and worker together, or the whole machine) stopped while the job ran, and the
        // job is only being reclaimed now that the app is back. Blaming a quiet worker there
        // sends the user hunting for worker errors that were never written. An empty start
        // marker compares below every timestamp, keeping the generic wording.
        let session_started = self.session_started_at.as_deref().unwrap_or("");
        let placeholders = placeholders_from(3, worker_ids.len());
        let mut job_params = vec![now_text.as_str(), session_started];
        job_params.extend(worker_ids.iter().map(String::as_str));
        transaction.execute(
            &format!(
                "
                update jobs
                   set status = 'interrupted',
                       stage = 'interrupted',
                       message = case
                           when (select last_seen_at from workers where workers.id = jobs.worker_id) < ?2
                           then 'SceneWorks stopped while this job was running.'
                           else 'Lost contact with the worker.'
                       end,
                       error = case
                           when (select last_seen_at from workers where workers.id = jobs.worker_id) < ?2
                           then 'SceneWorks stopped or restarted while this job was running, and its worker never reconnected. The last heartbeat was at '
                                || (select last_seen_at from workers where workers.id = jobs.worker_id)
                                || ' (UTC). The app, the worker, or the GPU driver may have crashed, or the app was closed; the app logs usually end at that moment, so check the operating system''s logs from that time. You can retry the job.'
                           else 'No heartbeat from the worker for {timeout_seconds}s. The worker may have crashed, hung, or lost its connection to the app. If it reconnects you can retry the job; if this keeps happening, check System → Logs.'
                       end,
                       completed_at = ?1,
                       updated_at = ?1,
                       worker_id = null,
                       attempt_token = null
                 where worker_id in ({placeholders})
                   and status in ({active})
                ",
                active = active_statuses_sql()
            ),
            params_from_iter(job_params),
        )?;

        let worker_placeholders = placeholders_from(2, worker_ids.len());
        let mut worker_params = vec![now_text.as_str()];
        worker_params.extend(worker_ids.iter().map(String::as_str));
        transaction.execute(
            &format!(
                "
                update workers
                   set status = 'offline',
                       current_job_id = null,
                       status_reason = null,
                       last_seen_at = ?1
                 where id in ({worker_placeholders})
                "
            ),
            params_from_iter(worker_params),
        )?;

        let updated_workers = self.workers_by_ids(&transaction, &worker_ids)?;
        let active_job_ids = active_jobs
            .iter()
            .map(|job| job.id.clone())
            .collect::<Vec<_>>();
        let updated_jobs = self.jobs_by_ids(&transaction, &active_job_ids)?;
        transaction.commit()?;
        Ok(StaleSweep {
            workers: updated_workers,
            jobs: updated_jobs,
        })
    }

    /// Surface a worker's abnormal death — killed by an uncatchable signal
    /// (SIGKILL/OOM, SIGABRT, SIGSEGV, …) or exited on its own with a non-zero
    /// status (e.g. a Rust panic, exit code 101) — as a terminal job FAILURE,
    /// instead of letting the heartbeat sweep later mark it the generic
    /// `interrupted` (which reads to the user like a frozen progress bar). The
    /// supervisor that reaped the child observes the termination — the only layer
    /// that can, since the death is uncatchable in-process — and calls this with
    /// the signal (when killed) or exit code (when it self-exited non-zero); a
    /// clean exit-0 is graceful and is never reported here. We fail the worker's
    /// still-active job with an actionable, attributed error and release the worker
    /// so the UI doesn't show it pinned to a dead job. Returns the failed job if
    /// the worker had an active one (else `None` — it died idle between jobs).
    /// (sc-4881 signals; sc-6320 non-signal exits)
    pub fn fail_worker_job_terminated(
        &self,
        worker_id: &str,
        signal: Option<i32>,
        exit_code: Option<i32>,
        panic_message: Option<&str>,
    ) -> JobsStoreResult<Option<JobSnapshot>> {
        Ok(self
            .fail_worker_jobs_terminated(worker_id, signal, exit_code, panic_message)?
            .into_iter()
            .next())
    }

    /// Fail every active row assigned to the dead process. Normal worker execution is
    /// serialized, but stale active rows must not remain stuck after a worker death.
    /// Only the worker's current job receives a panic receipt; older rows get the
    /// generic termination reason rather than a potentially false attribution.
    pub fn fail_worker_jobs_terminated(
        &self,
        worker_id: &str,
        signal: Option<i32>,
        exit_code: Option<i32>,
        panic_message: Option<&str>,
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        self.fail_worker_jobs_terminated_with_oom(worker_id, signal, exit_code, panic_message, None)
    }

    /// Variant of [`Self::fail_worker_jobs_terminated`] that preserves a typed
    /// [`crate::memory_guard::OutOfMemoryFailure`] recorded by the desktop supervisor's last-resort
    /// MLX worker watchdog (SW-7426 / E12 / D13), failing the worker's active job with the same
    /// typed error and structured `result.outOfMemory` payload as an in-process cooperative stop.
    pub fn fail_worker_jobs_terminated_with_oom(
        &self,
        worker_id: &str,
        signal: Option<i32>,
        exit_code: Option<i32>,
        panic_message: Option<&str>,
        out_of_memory: Option<&crate::memory_guard::OutOfMemoryFailure>,
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = utc_now();
        let worker_ids = [worker_id.to_owned()];
        let active_jobs = self.active_jobs_for_workers(&transaction, &worker_ids)?;
        let current_job_id: Option<String> = transaction
            .query_row(
                "select current_job_id from workers where id = ?1",
                params![worker_id],
                |row| row.get(0),
            )
            .optional()?
            .flatten();
        let mut failed = Vec::with_capacity(active_jobs.len());
        for job in active_jobs {
            let is_current_job = current_job_id.as_deref() == Some(job.id.as_str());
            let oom_for_job = out_of_memory.filter(|_| is_current_job);
            // Tailor the OOM/signal hint to the dead job's kind so the guidance is
            // actionable (sc-5567): an image-batch SIGKILL points at count/resolution,
            // not the training-only gradient-checkpointing remediation.
            let (message, error, updated_result_json) = if let Some(oom) = oom_for_job {
                let mut result = job.result.clone();
                result.insert(
                    crate::memory_guard::OUT_OF_MEMORY_RESULT_KEY.to_owned(),
                    serde_json::to_value(oom).expect("serializable out-of-memory failure"),
                );
                let result_json = serde_json::to_string(&result)?;
                (oom.summary_message(), oom.to_string(), Some(result_json))
            } else {
                let error = panic_message
                    .filter(|_| is_current_job)
                    .filter(|message| !message.is_empty())
                    .map(|message| {
                        let safe: String = message
                            .chars()
                            .filter(|c| !c.is_control())
                            .take(512)
                            .collect();
                        format!("Generator worker panicked and aborted before GPU cleanup: {safe}")
                    })
                    .unwrap_or_else(|| {
                        termination_failure_error(signal, exit_code, Some(&job.job_type))
                    });
                ("Worker process terminated unexpectedly.", error, None)
            };
            transaction.execute(
                &format!(
                    "
                    update jobs
                       set status = 'failed',
                           stage = 'failed',
                           message = ?2,
                           error = ?3,
                           result_json = coalesce(?4, result_json),
                           completed_at = ?1,
                           updated_at = ?1,
                           worker_id = null
                     where id = ?5
                       and status in ({active})
                    ",
                    active = active_statuses_sql()
                ),
                params![now, message, error, updated_result_json, job.id],
            )?;
            failed.push(self.get_job_on_connection(&transaction, &job.id)?);
        }
        // Preserve the endpoint's historical single-job response as the job
        // the child was actually running, even if stale rows were also failed.
        failed.sort_by_key(|job| current_job_id.as_deref() != Some(job.id.as_str()));
        // Release the worker so it isn't shown pinned to a now-failed job; the
        // supervisor restarts the child, which re-registers itself fresh.
        transaction.execute(
            "
            update workers
               set status = 'offline',
                   current_job_id = null,
                   status_reason = null,
                   last_seen_at = ?1
             where id = ?2
            ",
            params![now, worker_id],
        )?;
        transaction.commit()?;
        Ok(failed)
    }

    /// macOS "MLX-required" grace sweep (epic 3482 / sc-3483). When `mlx_required`, the
    /// synthetic non-mlx descriptor never claims an MLX-eligible job — it defers unconditionally
    /// to the in-process `mlx` worker (see `should_defer_*`). If no **live** `mlx` worker
    /// claims such a job within the grace window — because the worker is down, never
    /// started, or has been crashed longer than the supervisor's auto-restart can
    /// self-heal — the job would otherwise sit queued forever. This fails those jobs
    /// terminal (`status = failed`) with an actionable `mlx_unavailable` error naming the
    /// model + job type, so the failure is loud and points at the real gap instead of
    /// entering the legacy MPS compatibility branch.
    ///
    /// "Live `mlx` worker" = a `gpu_id = 'mlx'` worker that is not offline and has
    /// heartbeat within the grace window. While one exists (even if it is merely busy),
    /// this is a no-op and the job waits to be claimed; a transient `mlx` crash that the
    /// supervisor restarts inside the window therefore never fails a job. `grace_seconds`
    /// reuses the stale-worker timeout for exactly that reason.
    ///
    /// Off (`mlx_required == false`) it returns immediately, so Windows/Linux/Docker and
    /// the Mac build before the final cutover (sc-3492) are completely unaffected. Returns
    /// the jobs it failed so the caller can surface the structured event in System → Logs
    /// and publish their updates.
    pub fn fail_stranded_mlx_jobs(
        &self,
        mlx_required: bool,
        grace_seconds: u64,
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        if !mlx_required {
            return Ok(Vec::new());
        }
        let now = now_unix_seconds();
        let grace = i64::try_from(grace_seconds.max(1)).unwrap_or(i64::MAX);
        let cutoff = format_unix_seconds(now.saturating_sub(grace));
        // Most polls have no expired queued jobs, or a live MLX worker. Check those
        // no-op conditions without waiting for the write mutex. A negative probe is
        // rechecked under the write transaction before any jobs are failed.
        if self.probe_maintenance(|connection| {
            Ok(!old_queued_jobs_exist(connection, &cutoff)?
                || live_mlx_worker_exists(connection, &cutoff)?)
        })? {
            return Ok(Vec::new());
        }
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if live_mlx_worker_exists(&transaction, &cutoff)? {
            return Ok(Vec::new());
        }

        // Candidates: still queued and old enough to have outlived the grace window. A job
        // newer than the cutoff keeps waiting (bounded), so a job created mid-outage isn't
        // failed instantly — it gets the full window for an `mlx` worker to appear.
        let mut statement = transaction.prepare(
            "
            select * from jobs
             where status = 'queued'
               and created_at < ?1
             order by created_at asc
            ",
        )?;
        let candidates = collect_jobs(statement.query_map(params![cutoff], row_to_job)?)?;
        drop(statement);

        let failed_ids = fail_queued_jobs(
            &transaction,
            &format_unix_seconds(now),
            candidates.into_iter().filter_map(|job| {
                if !job_is_any_mlx_eligible(&job) {
                    return None;
                }
                let error = mlx_unavailable_error(&job, grace_seconds);
                Some((job.id, "MLX worker unavailable.", error))
            }),
        )?;
        let failed = self.jobs_by_ids(&transaction, &failed_ids)?;
        transaction.commit()?;
        Ok(failed)
    }

    /// macOS "MLX-unsupported" enforce sweep (epic 3482 / sc-3484). When `mlx_required` AND
    /// `enforce`, fails every queued job the Rust/MLX flow can't run (`mac_rust_supported`
    /// returns `Err`) terminal with a feature-precise `mlx_unsupported` error — the forcing
    /// function that turns an unsupported native gap into a loud, named failure instead of leaving
    /// it queued. Unlike the stranded sweep there is no grace window: an unsupported job is
    /// permanently unsupported until its surface is ported or dropped, so it fails immediately.
    ///
    /// Default mode is **warn** (`enforce == false`) → this sweep is a no-op; normal capability
    /// routing either finds a capable native worker or leaves the job queued. Flipping
    /// `mlx_required` on for observation surfaces the gap list. Off (`!mlx_required`) →
    /// immediate no-op, so Windows/Linux/Docker are unaffected. MLX-*eligible* jobs are
    /// `Ok` here and handled by `fail_stranded_mlx_jobs`/routing — the two sweeps partition
    /// the queue and never touch the same job. Returns `(job, reason)` pairs so the caller can
    /// emit the structured event.
    pub fn fail_unsupported_mlx_jobs(
        &self,
        mlx_required: bool,
        enforce: bool,
    ) -> JobsStoreResult<Vec<(JobSnapshot, UnsupportedReason)>> {
        if !mlx_required || !enforce || !self.probe_maintenance(queued_jobs_exist)? {
            return Ok(Vec::new());
        }
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut statement = transaction
            .prepare("select * from jobs where status = 'queued' order by created_at asc")?;
        let candidates = collect_jobs(statement.query_map([], row_to_job)?)?;
        drop(statement);

        let failed = candidates
            .into_iter()
            .filter_map(|job| {
                mac_rust_supported(&job)
                    .err()
                    .map(|reason| (job.id, reason))
            })
            .collect::<Vec<_>>();
        let failed_ids = fail_queued_jobs(
            &transaction,
            &format_unix_seconds(now_unix_seconds()),
            failed.iter().map(|(id, reason)| {
                (
                    id.clone(),
                    "Not supported by the MLX flow on macOS.",
                    reason.error_message(),
                )
            }),
        )?;
        let updated_jobs = self.jobs_by_ids(&transaction, &failed_ids)?;
        transaction.commit()?;
        Ok(updated_jobs
            .into_iter()
            .zip(failed.into_iter().map(|(_job_id, reason)| reason))
            .collect())
    }

    /// Off-Mac candle grace sweep (sc-5502, epic 5483) — the Windows/Linux twin of
    /// [`Self::fail_stranded_mlx_jobs`]. When `candle_required`, fails any candle-eligible job left
    /// queued past the grace window when no live candle worker exists, terminal with
    /// `candle_unavailable` — so a deployment can fail loudly instead of queuing forever.
    ///
    /// "Live candle worker" = a worker advertising the exact `candle` marker capability that is not
    /// offline and has a heartbeat within `grace_seconds`. Capabilities are decoded through the same
    /// typed parser as `row_to_worker`, rather than substring-matching JSON.
    /// While one exists (even merely busy) this is a no-op and candle-eligible jobs wait, so a
    /// transient candle crash the supervisor restarts inside the window never fails a job. Off
    /// (`!candle_required`) it returns immediately, leaving normal capability routing unaffected.
    /// Returns the jobs it failed so the caller can surface the
    /// structured event and publish their updates.
    pub fn fail_stranded_candle_jobs(
        &self,
        candle_required: bool,
        grace_seconds: u64,
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        if !candle_required {
            return Ok(Vec::new());
        }
        let now = now_unix_seconds();
        let grace = i64::try_from(grace_seconds.max(1)).unwrap_or(i64::MAX);
        let cutoff = format_unix_seconds(now.saturating_sub(grace));
        // Most polls have no expired queued jobs, or a live Candle worker. Check those
        // no-op conditions without waiting for the write mutex. A negative probe is
        // rechecked under the write transaction before any jobs are failed.
        if self.probe_maintenance(|connection| {
            Ok(!old_queued_jobs_exist(connection, &cutoff)?
                || live_candle_worker_exists(connection, &cutoff)?)
        })? {
            return Ok(Vec::new());
        }
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if live_candle_worker_exists(&transaction, &cutoff)? {
            return Ok(Vec::new());
        }

        // Candidates: still queued and old enough to have outlived the grace window. A job newer
        // than the cutoff keeps waiting (bounded), so a job created mid-outage isn't failed
        // instantly — it gets the full window for a candle worker to appear.
        let mut statement = transaction.prepare(
            "
            select * from jobs
             where status = 'queued'
               and created_at < ?1
             order by created_at asc
            ",
        )?;
        let candidates = collect_jobs(statement.query_map(params![cutoff], row_to_job)?)?;
        drop(statement);

        let failed_ids = fail_queued_jobs(
            &transaction,
            &format_unix_seconds(now),
            candidates.into_iter().filter_map(|job| {
                if !job_is_any_candle_eligible(&job) {
                    return None;
                }
                let error = candle_unavailable_error(&job, grace_seconds);
                Some((job.id, "Candle worker unavailable.", error))
            }),
        )?;
        let failed = self.jobs_by_ids(&transaction, &failed_ids)?;
        transaction.commit()?;
        Ok(failed)
    }

    /// **The platform-reachability sweep (sc-19570).** Fails, terminal, every queued video job
    /// whose (model, mode) pair no lane that can exist on `host_os` will ever claim.
    ///
    /// This is where the platform-conditional refusal lives, and the reason it lives HERE rather
    /// than at `POST /api/v1/video/jobs`: an HTTP contract is not platform-dependent. The route
    /// answers `201` for the same body on every host; what varies is the job's *execution outcome*,
    /// which is inherently a property of the machine. sc-19570 shipped the refusal as a `400` first
    /// and that was ruled out — the published surface must not differ by OS.
    ///
    /// It closes the real defect, which is not "the request was accepted" but "the job never
    /// terminates": an MLX-only pair submitted off-Mac sat `queued` / "Waiting for an available
    /// worker." with no error and no terminal state, forever. None of the four existing sweeps
    /// rescues it. [`Self::fail_stranded_candle_jobs`] returns early the moment ANY live candle
    /// worker exists — and one normally does; the job is unclaimable, not unserved. Its `mlx` twin
    /// is `mlx_required`-gated and inert off-Mac. Both `fail_unsupported_*` sweeps default to
    /// **warn**. So the job fell through all four.
    ///
    /// **No flag and no grace window,** unlike every sweep above it. Unreachability is structural
    /// rather than transient: no worker capable of claiming the job can register on this OS at all,
    /// so there is no window to wait out, and gating it behind a rollout switch would leave the
    /// hang in place for every default deployment — which is exactly the state sc-19570 found. On
    /// macOS it is inert by construction ([`video_request_is_claimable_on_platform`] returns `true`
    /// there unconditionally), so no Mac-served pair is touched.
    ///
    /// Scoped to the four video job types via `video_job_is_platform_unreachable` — the same
    /// range `create_video_job` enqueues — so it can never reach an image, training or upscale job.
    /// Returns the jobs it failed so the caller can emit the structured event and publish updates.
    pub fn fail_platform_unreachable_jobs(
        &self,
        host_os: &str,
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        // Cheap exit on the platform where this can never fire, before taking the write lock.
        if matches!(host_os, "macos" | "darwin") {
            *self.last_platform_reachability_sweep.lock() =
                PlatformReachabilitySweepStats::default();
            return Ok(Vec::new());
        }
        // Test the same durable candidate predicate without serializing idle workers
        // behind a writer. The writer query rechecks it before hydration and failure.
        let predicate = format!(
            "status = 'queued'
             and type in ({video_types})
             and claim_candle_eligible = 0
             and claim_facts_version = ?1
             and claim_payload_revision = payload_revision",
            video_types = platform_reachability_video_job_types_sql(),
        );
        if !self.probe_maintenance(|connection| {
            Ok(connection
                .prepare_cached(&format!(
                    "select exists(select 1 from jobs where {predicate})"
                ))?
                .query_row(params![CLAIM_ROUTING_FACTS_VERSION], |row| {
                    row.get::<_, bool>(0)
                })?)
        })? {
            *self.last_platform_reachability_sweep.lock() =
                PlatformReachabilitySweepStats::default();
            return Ok(Vec::new());
        }
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = now_unix_seconds();
        let mut statement = transaction.prepare(&format!(
            "select * from jobs where {predicate} order by created_at asc, rowid asc",
        ))?;
        let candidates =
            collect_jobs(statement.query_map(params![CLAIM_ROUTING_FACTS_VERSION], row_to_job)?)?;
        drop(statement);
        let sweep_stats = PlatformReachabilitySweepStats {
            candidate_rows_scanned: candidates.len(),
            snapshots_hydrated: candidates.len(),
        };

        let failed_ids = fail_queued_jobs(
            &transaction,
            &format_unix_seconds(now),
            candidates.into_iter().filter_map(|job| {
                if !video_job_is_platform_unreachable(&job, host_os) {
                    return None;
                }
                let error = platform_unreachable_error(&job, host_os);
                Some((job.id, "This mode has no backend on this platform.", error))
            }),
        )?;
        let failed = self.jobs_by_ids(&transaction, &failed_ids)?;
        transaction.commit()?;
        *self.last_platform_reachability_sweep.lock() = sweep_stats;
        Ok(failed)
    }

    /// Off-Mac "candle-unsupported" enforce sweep (sc-5502, epic 5483) — the Windows/Linux twin of
    /// [`Self::fail_unsupported_mlx_jobs`]. When `candle_required` AND `enforce`, fails every queued
    /// job the candle/CUDA flow can't run ([`candle_supported`] returns `Err`) terminal with a
    /// feature-precise `candle_unsupported` error — the forcing function that turns an unsupported
    /// native gap into a loud, named failure instead of leaving it queued. Unlike the stranded sweep there is
    /// no grace window: an unsupported job is permanently unsupported until its surface is ported or
    /// dropped, so it fails immediately.
    ///
    /// Default mode is **warn** (`enforce == false`) → this sweep is a no-op; normal capability
    /// routing either finds a capable native worker or leaves the job queued. Flipping
    /// `candle_required` on for observation surfaces the gap list. Off (`!candle_required`) →
    /// immediate no-op. Candle-*eligible* jobs are `Ok`
    /// here and handled by routing / [`Self::fail_stranded_candle_jobs`] — the two sweeps partition
    /// the queue and never touch the same job. Returns `(job, reason)` pairs so the caller can emit
    /// the structured event.
    pub fn fail_unsupported_candle_jobs(
        &self,
        candle_required: bool,
        enforce: bool,
    ) -> JobsStoreResult<Vec<(JobSnapshot, UnsupportedReason)>> {
        if !candle_required || !enforce || !self.probe_maintenance(queued_jobs_exist)? {
            return Ok(Vec::new());
        }
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut statement = transaction
            .prepare("select * from jobs where status = 'queued' order by created_at asc")?;
        let candidates = collect_jobs(statement.query_map([], row_to_job)?)?;
        drop(statement);

        let failed = candidates
            .into_iter()
            .filter_map(|job| candle_supported(&job).err().map(|reason| (job.id, reason)))
            .collect::<Vec<_>>();
        let failed_ids = fail_queued_jobs(
            &transaction,
            &format_unix_seconds(now_unix_seconds()),
            failed.iter().map(|(id, reason)| {
                (
                    id.clone(),
                    "Not supported by the candle/CUDA flow off-Mac.",
                    reason.candle_error_message(),
                )
            }),
        )?;
        let updated_jobs = self.jobs_by_ids(&transaction, &failed_ids)?;
        transaction.commit()?;
        Ok(updated_jobs
            .into_iter()
            .zip(failed.into_iter().map(|(_job_id, reason)| reason))
            .collect())
    }

    pub fn claim_next_job(&self, worker_id: &str) -> JobsStoreResult<Option<JobSnapshot>> {
        Ok(self.claim_next_job_routed(worker_id, false)?.0)
    }

    /// Like [`Self::claim_next_job`], but also reports the native-GPU routing decision
    /// so the caller (the API claim handler) can log *why* a job landed where it did —
    /// the single most useful line for diagnosing an MLX-eligible job claimed elsewhere
    /// (sc-3449). A `None` decision means the claim was routing-neutral: no job was
    /// available, an unrelated balancing deferral fired, or the job is one no `mlx`
    /// worker would ever want.
    pub fn claim_next_job_routed(
        &self,
        worker_id: &str,
        mlx_required: bool,
    ) -> JobsStoreResult<(Option<JobSnapshot>, Option<RouteDecision>)> {
        self.claim_next_job_routed_with_portable_binding(worker_id, mlx_required, 0, None, None)
            .map(|(job, decision, _)| (job, decision))
    }

    /// A worker must explicitly advertise support before claiming a binding-bearing job.
    /// A versionless claim reaches only model-free jobs: an unbound historical model job is
    /// unclaimable for every protocol version until the API upgrades its carrier.
    pub fn claim_next_job_routed_with_portable_binding(
        &self,
        worker_id: &str,
        mlx_required: bool,
        portable_binding_version: u32,
        portable_backend: Option<&str>,
        portable_platform: Option<&str>,
    ) -> JobsStoreResult<(Option<JobSnapshot>, Option<RouteDecision>, Option<Value>)> {
        self.claim_next_job_routed_with_portable_binding_authenticated(
            worker_id,
            mlx_required,
            portable_binding_version,
            portable_backend,
            portable_platform,
            WorkerClaimProofs::default(),
        )
    }

    pub fn claim_next_job_routed_with_portable_binding_authenticated(
        &self,
        worker_id: &str,
        mlx_required: bool,
        portable_binding_version: u32,
        portable_backend: Option<&str>,
        portable_platform: Option<&str>,
        proofs: WorkerClaimProofs,
    ) -> JobsStoreResult<(Option<JobSnapshot>, Option<RouteDecision>, Option<Value>)> {
        let authenticated_for_dynamic_source = proofs.dynamic_source;
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        // BEGIN IMMEDIATE: take the write lock up front. The claim reads the worker, the
        // active-gpu-job guard and the full queued set before deciding, then writes. A
        // DEFERRED transaction holds only a read lock through those reads and tries to
        // upgrade at the first UPDATE — and SQLite returns SQLITE_BUSY *immediately* on a
        // lock upgrade (busy_timeout does not retry upgrades, to avoid deadlock), so two
        // overlapping claims would race and one would fail. IMMEDIATE serializes claimers.
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let worker = self.get_worker_on_connection(&transaction, worker_id)?;
        let route_key = match (portable_backend, portable_platform) {
            (Some(backend), Some(platform))
                if portable_binding_version
                    == crate::model_artifacts::portable_binding::PORTABLE_MODEL_BINDING_VERSION
                    && worker.platform.as_deref() == Some(platform)
                    && match backend {
                        "mlx" => worker.gpu_id.eq_ignore_ascii_case("mlx"),
                        "candle" => worker_is_candle(&worker),
                        "cpu" => worker.gpu_id.eq_ignore_ascii_case("cpu"),
                        _ => false,
                    } =>
            {
                Some(format!("{backend}:{platform}"))
            }
            _ => None,
        };
        // Every idle worker polls this. Reuse the parsed set instead of reading and parsing the
        // worker's multi-MB inventory on each poll.
        let worker_claims = self
            .worker_claim_set(&transaction, worker_id)?
            .unwrap_or_default();
        let worker_gpu_id = worker.gpu_id.clone();
        let has_active_gpu_job = active_gpu_job_exists(&transaction, &worker.gpu_id)?;
        let mut hydration = ClaimHydrationStats::default();

        // Initialization backfills every production row. A later mismatch can
        // therefore only come from an out-of-band writer or corruption; surface
        // it instead of silently hiding a claimable job behind the version filter.
        if let Some((job_id, stored_version, payload_revision, facts_payload_revision)) =
            transaction
                .query_row(
                    stale_claim_facts_probe_sql(),
                    params![CLAIM_ROUTING_FACTS_VERSION],
                    |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, i64>(1)?,
                            row.get::<_, i64>(2)?,
                            row.get::<_, i64>(3)?,
                        ))
                    },
                )
                .optional()?
        {
            *self.last_claim_hydration.lock() = hydration;
            return Err(JobsStoreError::StaleClaimRoutingFacts {
                job_id,
                stored_version,
                expected_version: CLAIM_ROUTING_FACTS_VERSION,
                payload_revision,
                facts_payload_revision,
            });
        }

        // Durable rank and enqueue age define scheduling. `rowid asc` preserves
        // insertion order when two queued rows share the same timestamp.
        let mut statement = transaction.prepare(claim_candidates_sql())?;
        let queued_rows = collect_claim_candidates(statement.query_map(
            params![
                worker.gpu_id,
                i64::from(has_active_gpu_job),
                CLAIM_ROUTING_FACTS_VERSION,
                route_key,
                worker_id,
                i64::from(authenticated_for_dynamic_source),
                i64::from(proofs.api_local),
            ],
            row_to_claim_candidate,
        )?)?;
        // No row cap (sc-1630): a compatible job must remain visible behind any number of
        // incompatible rows. The scan reads only the durable routing header, held in the
        // covering `CLAIM_HEADER_INDEX` and `job_claim_routes` rather than the job record;
        // full snapshot + JSON hydration happens only after that header says the worker could
        // plausibly run the row. This preserves capability routing and FIFO/priority selection
        // without turning a large incompatible prefix into unbounded JSON work.
        let queued = match choose_claimable_job_from_candidates(
            &transaction,
            queued_rows,
            &worker,
            &mut hydration,
            portable_backend.zip(portable_platform),
            &worker_claims,
            authenticated_for_dynamic_source,
        ) {
            Ok(queued) => queued,
            Err(error) => {
                *self.last_claim_hydration.lock() = hydration;
                return Err(error);
            }
        };
        let Some(queued) = queued else {
            *self.last_claim_hydration.lock() = hydration;
            return Ok((None, None, None));
        };
        drop(statement);
        let portable_binding = Self::read_portable_binding(&transaction, &queued.id)?;
        if let Some(binding) = &portable_binding {
            let typed: crate::model_artifacts::portable_binding::PortableJobBinding =
                serde_json::from_value(binding.clone())?;
            typed
                .select_route(
                    portable_backend.unwrap_or_default(),
                    portable_platform.unwrap_or_default(),
                )
                .map_err(|error| JobsStoreError::InvalidStatus(error.to_string()))?;
        }
        if should_defer_auto_gpu_claim(&transaction, &queued, &worker)? {
            *self.last_claim_hydration.lock() = hydration;
            return Ok((None, None, None));
        }
        let mlx_deferral_allowed = portable_binding.is_none()
            || portable_mlx_worker_can_claim(&transaction, &queued, &worker, false)?;
        if mlx_deferral_allowed
            && (should_defer_image_to_mlx_worker(&transaction, &queued, &worker, mlx_required)?
                || should_defer_video_to_mlx_worker(&transaction, &queued, &worker, mlx_required)?
                || should_defer_training_to_mlx_worker(
                    &transaction,
                    &queued,
                    &worker,
                    mlx_required,
                )?
                || should_defer_caption_to_mlx_worker(
                    &transaction,
                    &queued,
                    &worker,
                    mlx_required,
                )?
                || should_defer_understanding_to_mlx_worker(
                    &transaction,
                    &queued,
                    &worker,
                    mlx_required,
                )?)
        {
            // A non-mlx worker is yielding this MLX-eligible job to an idle mlx worker.
            let decision = RouteDecision::new(
                &queued,
                &worker_gpu_id,
                worker_id,
                "deferred_to_mlx",
                "idle_mlx_available",
            );
            *self.last_claim_hydration.lock() = hydration;
            return Ok((None, Some(decision), None));
        }

        let assigned_gpu = if is_non_gpu_job_type(queued.job_type.as_str()) {
            "cpu".to_owned()
        } else {
            worker_gpu_id.clone()
        };
        let now = utc_now();
        // sc-26691: the claim is the execution boundary every render crosses, so the resize mode
        // the worker is about to render with is stamped onto the persisted job here. A MiniMax-H3
        // job queued before the key existed then records the `match` it actually renders, and the
        // only unstamped H3 record left is one claimed and rendered before the upgrade (replayed
        // as the legacy `diffusers`). The stamp changes no routing fact, so the projected claim
        // facts stay current with the new payload revision.
        if queued.job_type == JobType::ModelImport {
            // Rotate the proof at every claim, including pre-upgrade queued imports. A stale
            // worker snapshot or legacy caller field cannot authorize the current execution.
            // This does not alter import recovery's authored-payload commitment.
            let mut payload = queued.payload.clone();
            mint_import_claim_capability(&mut payload)?;
            transaction.execute(
                "update jobs set payload_json = ?1, claim_payload_revision = payload_revision + 1
                  where id = ?2 and status = 'queued'",
                params![dumps(&payload)?, queued.id],
            )?;
        }
        if matches!(
            queued.job_type,
            JobType::VideoGenerate
                | JobType::VideoExtend
                | JobType::VideoBridge
                | JobType::PersonReplace
        ) {
            let mut payload = queued.payload.clone();
            if crate::video_request::stamp_claimed_reference_image_resize_mode(&mut payload) {
                transaction.execute(
                    "update jobs
                        set payload_json = ?1,
                            claim_payload_revision = payload_revision + 1
                      where id = ?2 and status = 'queued'",
                    params![dumps(&payload)?, queued.id],
                )?;
            }
        }
        let accepted_backend = if portable_binding.is_some() {
            portable_backend.unwrap_or_default()
        } else if is_non_gpu_job_type(queued.job_type.as_str()) {
            "cpu"
        } else if worker_is_candle(&worker) {
            "candle"
        } else if worker.gpu_id.eq_ignore_ascii_case("mlx") {
            "mlx"
        } else {
            "unknown"
        };
        let accepted_source_route = portable_binding
            .as_ref()
            .map(|binding| -> JobsStoreResult<Value> {
                let typed: crate::model_artifacts::portable_binding::PortableJobBinding =
                    serde_json::from_value(binding.clone())?;
                let route = typed
                    .select_route(
                        portable_backend.unwrap_or_default(),
                        portable_platform.unwrap_or_default(),
                    )
                    .map_err(|error| JobsStoreError::InvalidStatus(error.to_string()))?;
                Ok(serde_json::to_value(route)?)
            })
            .transpose()?;
        let accepted = self.get_job_on_connection(&transaction, &queued.id)?;
        let accepted_binding_sha256 = execution_binding_sha256(
            &accepted,
            &assigned_gpu,
            &portable_binding,
            accepted_backend,
            &accepted_source_route,
        )?;
        let replay_expected: Option<String> = transaction.query_row(
            "select exact_replay_expected_json from jobs where id = ?1",
            params![queued.id],
            |row| row.get(0),
        )?;
        if let Some(encoded) = replay_expected {
            use crate::execution_receipt::{ReplayUnavailable, TrustedExecutionReceipt};
            let expected: TrustedExecutionReceipt = serde_json::from_str(&encoded)?;
            let expected_payload_sha256: String = transaction.query_row(
                "select exact_replay_payload_sha256 from jobs where id = ?1",
                params![queued.id],
                |row| row.get(0),
            )?;
            if expected.worker_id != worker_id
                || expected.accepted_device != assigned_gpu
                || expected.accepted_backend != accepted_backend
                || expected.accepted_source_route != accepted_source_route
                || expected.inference_revision != crate::inference_provenance::INFERENCE_REVISION
                || crate::execution_receipt::json_sha256(&Value::Object(accepted.payload.clone()))?
                    != expected_payload_sha256
            {
                return Err(JobsStoreError::ReplayUnavailable(ReplayUnavailable::new(
                    "replay_binding_changed",
                    "source",
                )));
            }
        }
        // Always mint a non-optional attempt identity and private attempt token on every claim
        // independent of `authenticated_for_dynamic_source` (`SW-7059` / APP-5 / §4.4).
        let attempt_id = format!(
            "att_{}",
            random_hex(16)
                .map_err(|error| JobsStoreError::Io(std::io::Error::other(error.to_string())))?
        );
        let attempt_token = random_hex(32)
            .map_err(|error| JobsStoreError::Io(std::io::Error::other(error.to_string())))?;
        // Only a worker proving its derived private key receives the dynamic-source execution
        // receipt capability. An unauthenticated legacy worker can still complete its old job
        // contract, but it cannot publish a trusted execution receipt or enable exact replay.
        let execution_capability = authenticated_for_dynamic_source
            .then(|| random_hex(32))
            .transpose()
            .map_err(|error| JobsStoreError::Io(std::io::Error::other(error.to_string())))?;
        transaction.execute(
            "
            update jobs
               set status = 'preparing',
                   assigned_gpu = ?1,
                   worker_id = ?2,
                   stage = 'preparing',
                   message = 'Worker claimed job.',
                   started_at = coalesce(started_at, ?3),
                   updated_at = ?3,
                   execution_claim_capability = ?5,
                   execution_claim_binding_sha256 = ?6,
                   execution_claim_backend = ?7,
                   execution_claim_source_route_json = ?8,
                   execution_receipt_json = null,
                   attempt_id = ?9,
                   attempt_token = ?10,
                   finalization_key = null,
                   committed_attempt_id = null,
                   committed_artifact_ids_json = null,
                   committed_result_sha256 = null,
                   completion_event_pending = 0
             where id = ?4 and status = 'queued'
            ",
            params![
                assigned_gpu,
                worker_id,
                now,
                queued.id,
                execution_capability,
                accepted_binding_sha256,
                accepted_backend,
                accepted_source_route.as_ref().map(dumps).transpose()?,
                attempt_id,
                attempt_token,
            ],
        )?;
        transaction.execute(
            "update workers set status = 'busy', current_job_id = ?1, last_seen_at = ?2 where id = ?3",
            params![queued.id, now, worker_id],
        )?;
        let job = self.get_job_on_connection(&transaction, &queued.id)?;
        hydration.claimed_snapshot_hydrated += 1;
        transaction.commit()?;
        let decision = route_decision_for_claim(&queued, &worker);
        *self.last_claim_hydration.lock() = hydration;
        Ok((Some(job), decision, portable_binding))
    }

    /// Read the active attempt identity and private attempt capability for the current claiming
    /// worker (`SW-7059` / APP-5 / §4.4). Always present immediately after `claim_next_job_*`.
    /// Never project `attempt_token` into `JobSnapshot` or SSE events.
    pub fn active_attempt_claim(
        &self,
        job_id: &str,
        worker_id: &str,
    ) -> JobsStoreResult<Option<crate::attempt_staging::AttemptClaim>> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let row: Option<(Option<String>, Option<String>)> = connection
            .query_row(
                "select attempt_id, attempt_token from jobs
                  where id = ?1 and worker_id = ?2 and status = 'preparing'",
                params![job_id, worker_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        Ok(match row {
            Some((Some(attempt_id), Some(attempt_token))) => {
                Some(crate::attempt_staging::AttemptClaim {
                    attempt_id,
                    attempt_token,
                })
            }
            _ => None,
        })
    }

    /// Read-only authorization for checking the staged carry before accepting the terminal CAS.
    /// Progress acceptance rechecks all credentials after the file read, including cancellation.
    pub fn carry_preflight_project(
        &self,
        job_id: &str,
        worker_id: &str,
        attempt_id: &str,
        token: &str,
        capability: Option<&str>,
        result: &Map<String, Value>,
    ) -> JobsStoreResult<Option<(String, JsonObject)>> {
        let connection = self.open_connection()?;
        let current = self.get_job_on_connection(&connection, job_id)?;
        if current.worker_id.as_deref() != Some(worker_id)
            || is_terminal_status(current.status.as_str())
            || current.cancel_requested
        {
            return Ok(None);
        }
        let credentials: Option<(String, Option<String>)> = connection
            .query_row(
                "select attempt_token, execution_claim_capability from jobs \
                 where id = ?1 and attempt_id = ?2 and worker_id = ?3 and attempt_token is not null",
                params![job_id, attempt_id, worker_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let Some((actual_token, actual_capability)) = credentials else {
            return Ok(None);
        };
        if !bool::from(actual_token.as_bytes().ct_eq(token.as_bytes()))
            || actual_capability.as_deref().is_some_and(|actual| {
                !capability
                    .is_some_and(|value| bool::from(actual.as_bytes().ct_eq(value.as_bytes())))
            })
        {
            return Ok(None);
        }
        crate::project_store::validate_h3_continuity_result(
            &current,
            &JobStatus::Completed,
            Some(result),
        )
        .map_err(JobsStoreError::InvalidResultItem)?;
        crate::project_store::validate_ltx_continuity_result(
            &current,
            &JobStatus::Completed,
            Some(result),
        )
        .map_err(JobsStoreError::InvalidResultItem)?;
        Ok(current.project_id.map(|project| (project, current.payload)))
    }

    /// Preserve active or unpublished work, and allow recovery from the latest unsuccessful
    /// revision for the configured checkpoint retention period.
    pub fn keep_long_video_workspace(
        &self,
        project_id: &str,
        run_id: &str,
        retention_days: u32,
    ) -> JobsStoreResult<bool> {
        let connection = self.open_connection()?;
        let cutoff = format_unix_seconds(
            now_unix_seconds().saturating_sub(i64::from(retention_days) * 86_400),
        );
        let verdict = connection
            .query_row(
                "select status, updated_at, progress_side_effects_pending from jobs \
             where project_id = ?1 and type = 'video_generate' and \
             json_extract(payload_json, '$.longVideoRunId') = ?2 order by rowid desc limit 1",
                params![project_id, run_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, bool>(2)?,
                    ))
                },
            )
            .optional()?;
        Ok(verdict.is_some_and(|(status, updated_at, publishing)| {
            publishing
                || !is_terminal_status(&status)
                || status != JobStatus::Completed.as_str()
                    && (retention_days == 0 || updated_at >= cutoff)
        }))
    }

    /// Only the newest revision can offer playback or be resumed in a shared workspace.
    pub fn long_video_review_attempt(
        &self,
        project_id: &str,
        job_id: &str,
        run_id: &str,
    ) -> JobsStoreResult<Option<String>> {
        let connection = self.open_connection()?;
        let latest: Option<(String, Option<String>)> = connection.query_row(
            "select id, coalesce(committed_attempt_id, attempt_id) from jobs where project_id = ?1 \
             and type = 'video_generate' and json_extract(payload_json, '$.longVideoRunId') = ?2 \
             order by rowid desc limit 1",
            params![project_id, run_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        ).optional()?;
        Ok(latest
            .filter(|(id, _)| id == job_id)
            .and_then(|(_, attempt)| attempt))
    }

    /// Return the winning or active `attempt_id` recorded on `job_id`, if any.
    pub fn job_attempt_id(&self, job_id: &str) -> JobsStoreResult<Option<String>> {
        let connection = self.open_connection()?;
        let row: Option<(Option<String>, Option<String>)> = connection
            .query_row(
                "select committed_attempt_id, attempt_id from jobs where id = ?1",
                params![job_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        Ok(row.and_then(|(committed, active)| committed.or(active)))
    }

    /// Return every `(job_id, attempt_id)` pair whose private attempt staging tree is still live
    /// (non-terminal job, or terminal job with pending side effects / pending completion event).
    /// Used by server startup orphan staging reclamation (`SW-7059`).
    pub fn live_attempt_staging_keys(
        &self,
    ) -> JobsStoreResult<std::collections::HashSet<(String, String)>> {
        let connection = self.open_connection()?;
        let mut statement = connection.prepare(&format!(
            "select id, attempt_id, committed_attempt_id
               from jobs
              where status not in ({terminal})
                 or progress_side_effects_pending = 1
                 or completion_event_pending = 1",
            terminal = terminal_statuses_sql(),
        ))?;
        let mut live = std::collections::HashSet::new();
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, Option<String>>(2)?,
            ))
        })?;
        for row in rows {
            let (job_id, active, committed) = row?;
            if let Some(attempt_id) = active {
                live.insert((job_id.clone(), attempt_id));
            }
            if let Some(attempt_id) = committed {
                live.insert((job_id, attempt_id));
            }
        }
        Ok(live)
    }

    /// Point-in-time check of whether `(job_id, attempt_id)` is still live (non-terminal job,
    /// or terminal job with pending side effects / pending completion event). Used right before
    /// deleting a candidate orphaned staging directory so a concurrent `/api/v1/jobs/claim` can
    /// never have its staging removed out from under it (`SW-7059`).
    pub fn is_attempt_staging_live(&self, job_id: &str, attempt_id: &str) -> JobsStoreResult<bool> {
        let connection = self.open_connection()?;
        let live: bool = connection.query_row(
            &format!(
                "select exists(
                    select 1
                      from jobs
                     where id = ?1
                       and (attempt_id = ?2 or committed_attempt_id = ?2)
                       and (
                           status not in ({terminal})
                           or progress_side_effects_pending = 1
                           or completion_event_pending = 1
                       )
                )",
                terminal = terminal_statuses_sql(),
            ),
            params![job_id, attempt_id],
            |row| row.get(0),
        )?;
        Ok(live)
    }

    /// Atomically claim the deferred post-commit completion notification outbox bit (`1 -> 0`)
    /// once terminal side effects (`progress_side_effects_pending`) have cleared (`SW-7059` / §4.4).
    /// Returns `Ok(Some(snapshot))` ONLY to the single caller that transitioned `1 -> 0`, ensuring
    /// exactly one terminal `"job.updated"` notification fires across redelivery and recovery.
    pub fn claim_completion_event_publication(
        &self,
        job_id: &str,
    ) -> JobsStoreResult<Option<JobSnapshot>> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let changed = transaction.execute(
            "update jobs
                set completion_event_pending = 0
              where id = ?1
                and completion_event_pending = 1
                and progress_side_effects_pending = 0",
            params![job_id],
        )?;
        let snapshot = if changed == 1 {
            Some(self.get_job_on_connection(&transaction, job_id)?)
        } else {
            None
        };
        transaction.commit()?;
        Ok(snapshot)
    }

    /// The job and whether its terminal side effects (asset promotion and indexing into the
    /// result) are still pending. The tail clears the flag in the same update that writes the
    /// result, and both are read in one read transaction, so `false` means the result is final.
    pub fn get_job_with_side_effects_pending(
        &self,
        job_id: &str,
    ) -> JobsStoreResult<(JobSnapshot, bool)> {
        let mut connection = self.open_connection()?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Deferred)?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        let pending = self.progress_side_effects_pending_on_connection(&transaction, job_id)?;
        transaction.commit()?;
        Ok((job, pending))
    }

    /// Check whether `job_id` currently has a pending completion notification in the outbox.
    pub fn completion_event_pending(&self, job_id: &str) -> JobsStoreResult<bool> {
        let connection = self.open_connection()?;
        self.completion_event_pending_on_connection(&connection, job_id)
    }

    /// Read the secret only for the current claiming worker. The public job
    /// snapshot, SSE projection and result item API never include this column.
    pub fn execution_claim_capability(
        &self,
        job_id: &str,
        worker_id: &str,
    ) -> JobsStoreResult<Option<String>> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        connection
            .query_row(
                "select execution_claim_capability from jobs
                  where id = ?1 and worker_id = ?2 and status = 'preparing'",
                params![job_id, worker_id],
                |row| row.get(0),
            )
            .optional()
            .map(|value| value.flatten())
            .map_err(Into::into)
    }

    pub fn exact_replay_expected_for_claim(
        &self,
        job_id: &str,
        worker_id: &str,
    ) -> JobsStoreResult<Option<crate::execution_receipt::TrustedExecutionReceipt>> {
        let connection = self.open_connection()?;
        let encoded: Option<Option<String>> = connection
            .query_row(
                "select exact_replay_expected_json from jobs
                  where id = ?1 and worker_id = ?2 and status = 'preparing'",
                params![job_id, worker_id],
                |row| row.get(0),
            )
            .optional()?;
        encoded
            .flatten()
            .map(|value| serde_json::from_str(&value).map_err(Into::into))
            .transpose()
    }

    /// A receipt is usable for replay only after the terminal transition and
    /// its durable asset/catalog side effects have both completed.
    pub fn completed_execution_receipt(
        &self,
        job_id: &str,
    ) -> JobsStoreResult<Option<crate::execution_receipt::TrustedExecutionReceipt>> {
        let connection = self.open_connection()?;
        let row: Option<Option<String>> = connection
            .query_row(
                "select execution_receipt_json from jobs
                  where id = ?1 and status = 'completed'
                    and progress_side_effects_pending = 0",
                params![job_id],
                |row| row.get(0),
            )
            .optional()?;
        row.flatten()
            .map(|value| serde_json::from_str(&value).map_err(Into::into))
            .transpose()
    }

    /// Queue a separate exact-replay action from an accepted, complete receipt.
    /// This copies the original canonical payload and private source bindings in
    /// one transaction; retry and duplicate retain their existing semantics.
    pub fn create_exact_replay_job(
        &self,
        source_job_id: &str,
        worker_timeout_seconds: u64,
    ) -> JobsStoreResult<JobSnapshot> {
        use crate::execution_receipt::ReplayUnavailable;
        let unavailable = |reason, field| {
            JobsStoreError::ReplayUnavailable(ReplayUnavailable::new(reason, field))
        };
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let source = self.get_job_on_connection(&transaction, source_job_id)?;
        crate::request_validation::reject_retired_model_job(&source.job_type, &source.payload)
            .map_err(JobsStoreError::RetiredModel)?;
        if source.status != JobStatus::Completed
            || self.progress_side_effects_pending_on_connection(&transaction, source_job_id)?
        {
            return Err(unavailable("source_not_complete", "jobId"));
        }
        let encoded: Option<String> = transaction.query_row(
            "select execution_receipt_json from jobs where id = ?1",
            params![source_job_id],
            |row| row.get(0),
        )?;
        let RecordedExactReplay { receipt, route } = validate_recorded_exact_replay(
            encoded.as_deref(),
            &source.id,
            &source.job_type,
            &source.payload,
        )
        .map_err(JobsStoreError::ReplayUnavailable)?;
        let accepted_binding_sha256: Option<String> = transaction.query_row(
            "select execution_claim_binding_sha256 from jobs where id = ?1",
            params![source_job_id],
            |row| row.get(0),
        )?;
        if accepted_binding_sha256.as_deref() != Some(receipt.accepted_binding_sha256.as_str())
            || source.worker_id.as_deref() != Some(receipt.worker_id.as_str())
        {
            return Err(unavailable("receipt_changed", "executionReceipt"));
        }
        let portable_binding = Self::read_portable_binding(&transaction, source_job_id)?
            .ok_or_else(|| unavailable("source_binding_missing", "source"))?;
        let typed: crate::model_artifacts::portable_binding::PortableJobBinding =
            serde_json::from_value(portable_binding.clone())?;
        if !typed.routes.values().any(|candidate| {
            serde_json::to_value(candidate).as_ref().ok() == receipt.accepted_source_route.as_ref()
                && candidate.backend == receipt.accepted_backend
        }) {
            return Err(unavailable("source_route_changed", "source"));
        }
        if source.assigned_gpu.as_deref() != Some(receipt.accepted_device.as_str()) {
            return Err(unavailable("device_changed", "device"));
        }
        let worker = self
            .get_worker_on_connection(&transaction, &receipt.worker_id)
            .map_err(|_| unavailable("device_unavailable", "device"))?;
        let cutoff = format_unix_seconds(
            now_unix_seconds().saturating_sub(worker_timeout_seconds.min(i64::MAX as u64) as i64),
        );
        if matches!(
            worker.status,
            WorkerStatus::Offline | WorkerStatus::Unhealthy
        ) || worker.last_seen_at.as_str() < cutoff.as_str()
        {
            return Err(unavailable("device_unavailable", "device"));
        }
        if worker.gpu_id != receipt.accepted_device {
            return Err(unavailable("device_changed", "device"));
        }
        if !worker_supports_job(&worker, &source) {
            return Err(unavailable("route_unavailable", "route"));
        }
        let route_platform = route.platform.as_str();
        if worker.platform.as_deref() != Some(route_platform) {
            return Err(unavailable("device_changed", "device"));
        }
        // None once the row went offline (claims are dropped then). A worker revived by a claim
        // before its next heartbeat republishes them has no proven sources yet.
        let worker_claims = self
            .worker_claim_set(&transaction, &receipt.worker_id)?
            .unwrap_or_default();
        if !candidate_matches_portable_worker_sources(
            &transaction,
            source_job_id,
            Some((&receipt.accepted_backend, route_platform)),
            &worker_claims,
            true,
        )? {
            return Err(unavailable("source_unavailable", "source"));
        }
        let download_binding: Option<Value> = transaction
            .query_row(
                "select download_binding_json from jobs where id = ?1",
                params![source_job_id],
                |row| row.get::<_, Option<String>>(0),
            )?
            .map(|value| serde_json::from_str(&value))
            .transpose()?;
        let provenance = source
            .extra
            .get(crate::model_artifacts::provenance::MODEL_PROVENANCE_KEY);
        let mut payload = source.payload;
        if payload.contains_key(crate::project_store::LONG_VIDEO_RUN_ID_KEY) {
            bind_fresh_long_video_workspace(&mut payload)?;
        }
        let replay = self.create_job_on_connection(
            &transaction,
            CreateJob {
                job_type: source.job_type,
                project_id: source.project_id,
                project_name: source.project_name,
                payload,
                requested_gpu: receipt.accepted_device.clone(),
                source_job_id: Some(source.id),
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status: None,
                memory_warning: None,
            },
            None,
            provenance,
            false,
        )?;
        Self::write_download_binding(&transaction, &replay.id, download_binding.as_ref())?;
        Self::write_portable_binding(&transaction, &replay.id, Some(&portable_binding))?;
        let payload_sha256 =
            crate::execution_receipt::json_sha256(&Value::Object(replay.payload.clone()))?;
        transaction.execute(
            "update jobs set exact_replay_expected_json = ?1,
                             exact_replay_payload_sha256 = ?2 where id = ?3",
            params![encoded, payload_sha256, replay.id],
        )?;
        transaction.commit()?;
        Ok(replay)
    }

    pub fn update_job_progress(
        &self,
        job_id: &str,
        update: ProgressUpdate,
    ) -> JobsStoreResult<JobSnapshot> {
        self.update_job_progress_internal(job_id, update, false, false, None, None, None, None)
            .map(|outcome| outcome.job)
    }

    /// Accept progress for the HTTP API, durably marking terminal reports until
    /// their API-owned catalog/project side effects and result augmentation
    /// complete. Direct store callers use [`Self::update_job_progress`] and do
    /// not participate in that API handoff.
    pub fn update_job_progress_with_outcome(
        &self,
        job_id: &str,
        update: ProgressUpdate,
    ) -> JobsStoreResult<ProgressUpdateOutcome> {
        self.update_job_progress_internal(job_id, update, true, false, None, None, None, None)
    }

    /// HTTP terminal acceptance with an optional completed engine report.
    /// Receipt admission and the job terminal transition share one SQLite
    /// transaction; a stale claim or mismatched artifact set commits neither.
    pub fn update_job_progress_with_execution_receipt(
        &self,
        job_id: &str,
        update: ProgressUpdate,
        receipt: Option<&crate::execution_receipt::WorkerExecutionReceipt>,
        capability: Option<&str>,
    ) -> JobsStoreResult<ProgressUpdateOutcome> {
        self.update_job_progress_internal(
            job_id, update, true, false, None, receipt, capability, None,
        )
    }

    /// Authoritative HTTP progress and terminal acceptance bound to a claiming attempt
    /// (`SW-7059` / APP-5 / §4.4). Enforces winning-attempt ownership (`attempt_id` + `attempt_token`
    /// whenever the claimed row holds an `attempt_token`), cancel-barrier rejection,
    /// idempotent `(attempt_id, finalization_key)` redelivery verification, receipt admission,
    /// and durable side-effect + completion-event outbox recording in one `IMMEDIATE` transaction.
    pub fn update_job_progress_with_attempt(
        &self,
        job_id: &str,
        update: ProgressUpdate,
        attempt: Option<&AttemptProgressBinding<'_>>,
        receipt: Option<&crate::execution_receipt::WorkerExecutionReceipt>,
        capability: Option<&str>,
    ) -> JobsStoreResult<ProgressUpdateOutcome> {
        self.update_job_progress_internal(
            job_id, update, true, true, attempt, receipt, capability, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_job_progress_for_attempt_with_memory_warning(
        &self,
        job_id: &str,
        update: ProgressUpdate,
        attempt: Option<&AttemptProgressBinding<'_>>,
        receipt: Option<&crate::execution_receipt::WorkerExecutionReceipt>,
        capability: Option<&str>,
        memory_warning: Option<&crate::admission::MemoryWarning>,
    ) -> JobsStoreResult<ProgressUpdateOutcome> {
        self.update_job_progress_internal(
            job_id,
            update,
            true,
            true,
            attempt,
            receipt,
            capability,
            memory_warning,
        )
    }

    /// Persist or clear a job's below-minimum [`crate::admission::MemoryWarning`] (`SW-7417`,
    /// `E4`, `E5`). Stored in `memory_warning_json` outside `payload_json`.
    pub fn set_job_memory_warning(
        &self,
        job_id: &str,
        warning: Option<&crate::admission::MemoryWarning>,
    ) -> JobsStoreResult<JobSnapshot> {
        let encoded = warning.map(serde_json::to_string).transpose()?;
        let now = utc_now();
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let updated = transaction.execute(
            "update jobs set memory_warning_json = ?1, updated_at = ?2 where id = ?3",
            params![encoded, now, job_id],
        )?;
        if updated == 0 {
            return Err(JobsStoreError::NotFound(job_id.to_owned()));
        }
        let job = self.get_job_on_connection(&transaction, job_id)?;
        transaction.commit()?;
        Ok(job)
    }

    #[allow(clippy::too_many_arguments)]
    fn update_job_progress_internal(
        &self,
        job_id: &str,
        update: ProgressUpdate,
        track_terminal_side_effects: bool,
        require_attempt_credentials: bool,
        attempt: Option<&AttemptProgressBinding<'_>>,
        receipt: Option<&crate::execution_receipt::WorkerExecutionReceipt>,
        capability: Option<&str>,
        memory_warning: Option<&crate::admission::MemoryWarning>,
    ) -> JobsStoreResult<ProgressUpdateOutcome> {
        if !JOB_STATUSES.contains(&update.status.as_str()) {
            return Err(JobsStoreError::InvalidStatus(
                update.status.as_str().to_owned(),
            ));
        }

        if !update.progress.is_finite() {
            return Err(JobsStoreError::InvalidNumber("progress".to_owned()));
        }
        if update.eta_seconds.is_some_and(|value| !value.is_finite()) {
            return Err(JobsStoreError::InvalidNumber("etaSeconds".to_owned()));
        }
        if update
            .peak_gpu_memory_pct
            .is_some_and(|value| !value.is_finite())
        {
            return Err(JobsStoreError::InvalidNumber("peakGpuMemoryPct".to_owned()));
        }
        if update
            .peak_gpu_load_pct
            .is_some_and(|value| !value.is_finite())
        {
            return Err(JobsStoreError::InvalidNumber("peakGpuLoadPct".to_owned()));
        }

        let attempt_binding = attempt.copied().unwrap_or_default();

        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        // Guard against zombie-worker writes (sc-4172) and superseded attempts (SW-7059):
        // a worker that went silent long enough for the stale sweep to mark its job
        // `interrupted` (or whose job was reclaimed or canceled) must never resurrect or
        // publish into the job with a late report.
        let current = self.get_job_on_connection(&transaction, job_id)?;
        struct AttemptRowState {
            attempt_id: Option<String>,
            attempt_token: Option<String>,
            committed_attempt_id: Option<String>,
            committed_finalization_key: Option<String>,
            committed_artifact_ids_json: Option<String>,
            committed_result_sha256: Option<String>,
        }
        let AttemptRowState {
            attempt_id: stored_attempt_id,
            attempt_token: stored_attempt_token,
            committed_attempt_id,
            committed_finalization_key,
            committed_artifact_ids_json,
            committed_result_sha256,
        } = transaction.query_row(
            "select attempt_id, attempt_token, committed_attempt_id,
                    finalization_key, committed_artifact_ids_json, committed_result_sha256
               from jobs where id = ?1",
            params![job_id],
            |row| {
                Ok(AttemptRowState {
                    attempt_id: row.get(0)?,
                    attempt_token: row.get(1)?,
                    committed_attempt_id: row.get(2)?,
                    committed_finalization_key: row.get(3)?,
                    committed_artifact_ids_json: row.get(4)?,
                    committed_result_sha256: row.get(5)?,
                })
            },
        )?;
        let token_matches = |submitted: &str, stored: &str| -> bool {
            stored.len() == submitted.len()
                && bool::from(stored.as_bytes().ct_eq(submitted.as_bytes()))
        };
        // A keyed claim makes every terminal transition private, even when a
        // provider can only report that execution facts are unavailable. A
        // client that knows a worker ID cannot finish the job first and erase
        // the worker's opportunity to publish its receipt.
        if is_terminal_status(update.status.as_str()) {
            let stored_secret: Option<String> = transaction.query_row(
                "select execution_claim_capability from jobs where id = ?1",
                params![job_id],
                |row| row.get(0),
            )?;
            if let Some(stored_secret) = stored_secret {
                let matches = capability.is_some_and(|submitted| {
                    stored_secret.len() == submitted.len()
                        && bool::from(stored_secret.as_bytes().ct_eq(submitted.as_bytes()))
                });
                if !matches {
                    return Err(JobsStoreError::NotJobOwner {
                        job_id: job_id.to_owned(),
                    });
                }
            }
        }
        let previous_status = current.status.clone();
        if is_terminal_status(current.status.as_str()) {
            let side_effects_pending =
                self.progress_side_effects_pending_on_connection(&transaction, job_id)?;
            let completion_event_pending =
                self.completion_event_pending_on_connection(&transaction, job_id)?;
            // Verify winning-attempt ownership before allowing idempotent redelivery. Whenever
            // `stored_attempt_token` is present on the row and attempt credentials are enforced
            // (all HTTP/attempt-bound progress calls), BOTH `attemptId` and `attemptToken` MUST
            // be supplied and match the committed winning attempt. Any other attempt or missing
            // credentials is rejected with `AttemptSuperseded`.
            let winning_attempt = committed_attempt_id
                .as_deref()
                .or(stored_attempt_id.as_deref());
            if require_attempt_credentials && stored_attempt_token.is_some() {
                let stored_token = stored_attempt_token.as_deref().expect("checked is_some");
                let valid_id = attempt_binding.attempt_id.is_some()
                    && attempt_binding.attempt_id == winning_attempt;
                let valid_token = attempt_binding
                    .attempt_token
                    .is_some_and(|submitted| token_matches(submitted, stored_token));
                if !valid_id || !valid_token {
                    return Err(JobsStoreError::AttemptSuperseded {
                        job_id: job_id.to_owned(),
                        attempt_id: attempt_binding.attempt_id.map(str::to_owned),
                        reason: format!("job already terminal ({})", current.status.as_str()),
                    });
                }
            } else if let Some(submitted_attempt_id) = attempt_binding.attempt_id {
                if winning_attempt != Some(submitted_attempt_id)
                    || stored_attempt_token.as_deref().is_some_and(|stored| {
                        attempt_binding
                            .attempt_token
                            .is_none_or(|submitted| !token_matches(submitted, stored))
                    })
                    || (committed_attempt_id.is_none() && stored_attempt_token.is_none())
                {
                    return Err(JobsStoreError::AttemptSuperseded {
                        job_id: job_id.to_owned(),
                        attempt_id: Some(submitted_attempt_id.to_owned()),
                        reason: format!("job already terminal ({})", current.status.as_str()),
                    });
                }
            } else if let Some(submitted_token) = attempt_binding.attempt_token {
                if stored_attempt_token
                    .as_deref()
                    .is_none_or(|stored| !token_matches(submitted_token, stored))
                {
                    return Err(JobsStoreError::AttemptSuperseded {
                        job_id: job_id.to_owned(),
                        attempt_id: None,
                        reason: format!("job already terminal ({})", current.status.as_str()),
                    });
                }
            }
            // Idempotent re-report of the same terminal status (e.g. a lost-ack retry with the
            // same `(attempt_id, finalization_key)`) succeeds without mutating the row, ONLY
            // after verifying status, finalizationKey, canonical terminal result digest, ordered
            // artifact_ids, and TrustedExecutionReceipt match the committed winner (`SW-7059` / AC2.3).
            if current.status == update.status {
                match (update.worker_id.as_deref(), current.worker_id.as_deref()) {
                    (Some(reporter), Some(owner)) if reporter == owner => {}
                    _ => {
                        return Err(JobsStoreError::NotJobOwner {
                            job_id: job_id.to_owned(),
                        });
                    }
                }
                let effective_attempt = attempt_binding
                    .attempt_id
                    .or(committed_attempt_id.as_deref())
                    .or(stored_attempt_id.as_deref())
                    .unwrap_or_default()
                    .to_owned();
                let effective_key = attempt_binding
                    .finalization_key
                    .or(committed_finalization_key.as_deref())
                    .unwrap_or_default()
                    .to_owned();
                if committed_finalization_key.as_deref() != attempt_binding.finalization_key {
                    return Err(JobsStoreError::ConflictingFinalization {
                        job_id: job_id.to_owned(),
                        attempt_id: effective_attempt,
                        finalization_key: effective_key,
                        detail: match (
                            committed_finalization_key.as_deref(),
                            attempt_binding.finalization_key,
                        ) {
                            (Some(committed_key), Some(submitted_key)) => format!(
                                "finalizationKey '{submitted_key}' does not match committed key '{committed_key}'"
                            ),
                            (Some(committed_key), None) => format!(
                                "redelivery omitted committed finalizationKey '{committed_key}'"
                            ),
                            (None, Some(submitted_key)) => format!(
                                "finalizationKey '{submitted_key}' does not match committed finalization without key"
                            ),
                            (None, None) => unreachable!(),
                        },
                    });
                }
                if let Some(committed_ids_json) = committed_artifact_ids_json.as_deref() {
                    let committed_ids: Vec<String> = serde_json::from_str(committed_ids_json)?;
                    let submitted_ids =
                        extract_ordered_artifact_ids(update.result.as_ref(), receipt);
                    if let Some(submitted_ids) = submitted_ids {
                        if submitted_ids != committed_ids {
                            return Err(JobsStoreError::ConflictingFinalization {
                                job_id: job_id.to_owned(),
                                attempt_id: effective_attempt,
                                finalization_key: effective_key,
                                detail: "ordered artifact_ids do not match committed winner"
                                    .to_owned(),
                            });
                        }
                    } else if !committed_ids.is_empty() {
                        return Err(JobsStoreError::ConflictingFinalization {
                            job_id: job_id.to_owned(),
                            attempt_id: effective_attempt,
                            finalization_key: effective_key,
                            detail: "redelivery omitted committed artifact_ids".to_owned(),
                        });
                    }
                }
                let submitted_result_sha256 = update
                    .result
                    .as_ref()
                    .map(|submitted| {
                        crate::execution_receipt::json_sha256(&Value::Object(submitted.clone()))
                    })
                    .transpose()?;
                match (
                    committed_result_sha256.as_deref(),
                    submitted_result_sha256.as_deref(),
                ) {
                    (Some(committed_digest), Some(submitted_digest)) => {
                        if committed_digest != submitted_digest {
                            return Err(JobsStoreError::ConflictingFinalization {
                                job_id: job_id.to_owned(),
                                attempt_id: effective_attempt,
                                finalization_key: effective_key,
                                detail: "terminal result payload does not match committed winner"
                                    .to_owned(),
                            });
                        }
                    }
                    (Some(_), None) => {
                        return Err(JobsStoreError::ConflictingFinalization {
                            job_id: job_id.to_owned(),
                            attempt_id: effective_attempt,
                            finalization_key: effective_key,
                            detail: "redelivery omitted committed terminal result".to_owned(),
                        });
                    }
                    (None, Some(_)) if committed_attempt_id.is_some() => {
                        return Err(JobsStoreError::ConflictingFinalization {
                            job_id: job_id.to_owned(),
                            attempt_id: effective_attempt,
                            finalization_key: effective_key,
                            detail: "terminal result payload supplied for finalization committed without result"
                                .to_owned(),
                        });
                    }
                    (None, _) => {}
                }
                let existing_receipt_json: Option<String> = transaction.query_row(
                    "select execution_receipt_json from jobs where id = ?1",
                    params![job_id],
                    |row| row.get(0),
                )?;
                match (existing_receipt_json.as_deref(), receipt) {
                    (Some(existing), Some(submitted_receipt)) => {
                        let committed_receipt: crate::execution_receipt::TrustedExecutionReceipt =
                            serde_json::from_str(existing)?;
                        if committed_receipt.version != submitted_receipt.version
                            || committed_receipt.execution != submitted_receipt.execution
                            || committed_receipt.outputs != submitted_receipt.outputs
                            || committed_receipt.stages != submitted_receipt.stages
                            || committed_receipt.low_res_start != submitted_receipt.low_res_start
                            || committed_receipt.chained_denoise_passes
                                != submitted_receipt.chained_denoise_passes
                        {
                            return Err(JobsStoreError::ConflictingFinalization {
                                job_id: job_id.to_owned(),
                                attempt_id: effective_attempt,
                                finalization_key: effective_key,
                                detail: "execution receipt does not match committed winner"
                                    .to_owned(),
                            });
                        }
                    }
                    (Some(_), None) => {
                        return Err(JobsStoreError::ConflictingFinalization {
                            job_id: job_id.to_owned(),
                            attempt_id: effective_attempt,
                            finalization_key: effective_key,
                            detail: "redelivery omitted committed execution receipt".to_owned(),
                        });
                    }
                    (None, Some(_)) => {
                        return Err(JobsStoreError::ConflictingFinalization {
                            job_id: job_id.to_owned(),
                            attempt_id: effective_attempt,
                            finalization_key: effective_key,
                            detail: "execution receipt supplied for finalization committed without receipt"
                                .to_owned(),
                        });
                    }
                    (None, None) => {}
                }
                return Ok(ProgressUpdateOutcome {
                    job: current,
                    previous_status,
                    applied: false,
                    side_effects_pending,
                    completion_event_pending,
                });
            }
            if let (Some(submitted_attempt), Some(submitted_key)) =
                (attempt_binding.attempt_id, attempt_binding.finalization_key)
            {
                if committed_attempt_id.as_deref() == Some(submitted_attempt)
                    && committed_finalization_key.as_deref() == Some(submitted_key)
                {
                    return Err(JobsStoreError::ConflictingFinalization {
                        job_id: job_id.to_owned(),
                        attempt_id: submitted_attempt.to_owned(),
                        finalization_key: submitted_key.to_owned(),
                        detail: format!(
                            "status '{}' conflicts with committed status '{}'",
                            update.status.as_str(),
                            current.status.as_str()
                        ),
                    });
                }
            }
            return Err(JobsStoreError::TerminalJobImmutable {
                job_id: job_id.to_owned(),
                status: current.status.as_str().to_owned(),
            });
        }
        // Non-terminal row: whenever a claimed row holds an `attempt_token` and attempt
        // credentials are enforced (all HTTP/attempt-bound progress calls), BOTH `attemptId`
        // and `attemptToken` MUST be supplied and match.
        if require_attempt_credentials && stored_attempt_token.is_some() {
            let stored_token = stored_attempt_token.as_deref().expect("checked is_some");
            let valid_id = attempt_binding.attempt_id.is_some()
                && attempt_binding.attempt_id == stored_attempt_id.as_deref();
            let valid_token = attempt_binding
                .attempt_token
                .is_some_and(|submitted| token_matches(submitted, stored_token));
            if !valid_id || !valid_token {
                let reason = if attempt_binding.attempt_id.is_none()
                    && attempt_binding.attempt_token.is_none()
                {
                    "attempt_credentials_required"
                } else if !valid_id {
                    "attempt_id_mismatch"
                } else {
                    "attempt_token_mismatch"
                };
                return Err(JobsStoreError::AttemptSuperseded {
                    job_id: job_id.to_owned(),
                    attempt_id: attempt_binding.attempt_id.map(str::to_owned),
                    reason: reason.to_owned(),
                });
            }
        } else if let Some(submitted_attempt_id) = attempt_binding.attempt_id {
            if stored_attempt_id.as_deref() != Some(submitted_attempt_id) {
                return Err(JobsStoreError::AttemptSuperseded {
                    job_id: job_id.to_owned(),
                    attempt_id: Some(submitted_attempt_id.to_owned()),
                    reason: "attempt_id_mismatch".to_owned(),
                });
            }
            if let Some(stored_token) = stored_attempt_token.as_deref() {
                if attempt_binding
                    .attempt_token
                    .is_none_or(|submitted| !token_matches(submitted, stored_token))
                {
                    return Err(JobsStoreError::AttemptSuperseded {
                        job_id: job_id.to_owned(),
                        attempt_id: Some(submitted_attempt_id.to_owned()),
                        reason: "attempt_token_mismatch".to_owned(),
                    });
                }
            }
        } else if let Some(submitted_token) = attempt_binding.attempt_token {
            if stored_attempt_token
                .as_deref()
                .is_none_or(|stored| !token_matches(submitted_token, stored))
            {
                return Err(JobsStoreError::AttemptSuperseded {
                    job_id: job_id.to_owned(),
                    attempt_id: None,
                    reason: "attempt_token_mismatch".to_owned(),
                });
            }
        }
        match (update.worker_id.as_deref(), current.worker_id.as_deref()) {
            (Some(reporter), Some(owner)) if reporter == owner => {}
            _ => {
                return Err(JobsStoreError::NotJobOwner {
                    job_id: job_id.to_owned(),
                });
            }
        }
        // AC2.2 (PLAN §4.4): reject `Completed` when `cancel_requested == 1`, preventing a
        // racing user cancel from letting a late worker commit and publish outputs.
        if update.status == JobStatus::Completed && current.cancel_requested {
            return Err(JobsStoreError::AttemptSuperseded {
                job_id: job_id.to_owned(),
                attempt_id: attempt_binding
                    .attempt_id
                    .map(str::to_owned)
                    .or_else(|| stored_attempt_id.clone()),
                reason: "cancel_requested".to_owned(),
            });
        }
        // Validate any staged paths in `assetWrites` before committing: staged files must be
        // strictly confined under `.staging/attempts/<job_id>/<active_attempt_id>/...` and
        // authenticated by the active attempt's `(attempt_id, attempt_token)`.
        if let Some(writes) = update
            .result
            .as_ref()
            .and_then(|result| result.get("assetWrites"))
            .and_then(Value::as_array)
        {
            let staged_attempt = crate::attempt_staging::validate_asset_writes_staging(
                writes,
                job_id,
                stored_attempt_id.as_deref(),
            )
            .map_err(|error| JobsStoreError::InvalidResultItem(error.to_string()))?;
            if let Some(staged_attempt) = staged_attempt {
                if attempt_binding.attempt_id != Some(staged_attempt.as_str()) {
                    return Err(JobsStoreError::AttemptSuperseded {
                        job_id: job_id.to_owned(),
                        attempt_id: attempt_binding.attempt_id.map(str::to_owned),
                        reason: "staged_attempt_binding_required".to_owned(),
                    });
                }
            }
        }
        crate::project_store::validate_h3_continuity_result(
            &current,
            &update.status,
            update.result.as_ref(),
        )
        .map_err(JobsStoreError::InvalidResultItem)?;
        crate::project_store::validate_ltx_continuity_result(
            &current,
            &update.status,
            update.result.as_ref(),
        )
        .map_err(JobsStoreError::InvalidResultItem)?;
        crate::h3_sequence::validate_linked_sequence_output(
            &current,
            &update.status,
            update.result.as_ref(),
        )
        .map_err(JobsStoreError::InvalidResultItem)?;
        crate::project_store::validate_long_video_progress(
            &current,
            &update.status,
            update.result.as_ref(),
        )
        .map_err(JobsStoreError::InvalidResultItem)?;
        if let Some(write) = update
            .result
            .as_ref()
            .and_then(|result| result.get("personTrackWrite"))
        {
            if current.job_type != JobType::PersonTrack || update.status != JobStatus::Completed {
                return Err(JobsStoreError::InvalidResultItem(
                    "Person track facts require completed person_track progress".to_owned(),
                ));
            }
            let Some(attempt_id) = stored_attempt_id.as_deref() else {
                return Err(JobsStoreError::InvalidResultItem(
                    "Person track write requires a claimed attempt".to_owned(),
                ));
            };
            if attempt_binding.attempt_id != Some(attempt_id) {
                return Err(JobsStoreError::AttemptSuperseded {
                    job_id: job_id.to_owned(),
                    attempt_id: attempt_binding.attempt_id.map(str::to_owned),
                    reason: "staged_attempt_binding_required".to_owned(),
                });
            }
            let (track, _) = crate::attempt_staging::validate_person_track_write(
                write,
                current.project_id.as_deref().unwrap_or_default(),
                job_id,
                attempt_id,
            )
            .map_err(|error| JobsStoreError::InvalidResultItem(error.to_string()))?;
            if track.get("sourceAssetId") != current.payload.get("sourceAssetId")
                || track
                    .get("representativeFrameAssetId")
                    .filter(|value| !value.is_null())
                    != current
                        .payload
                        .get("representativeFrameAssetId")
                        .filter(|value| !value.is_null())
            {
                return Err(JobsStoreError::InvalidResultItem(
                    "Person track source differs from job payload".to_owned(),
                ));
            }
        }
        if current.job_type == JobType::ImageAiAnalysis
            && update.status == JobStatus::Completed
            && update.result.is_none()
        {
            return Err(JobsStoreError::InvalidResultItem(
                "Image analysis requires a scored result".into(),
            ));
        }
        let mut result = update.result.clone();
        if let Some(result) = result.as_mut() {
            merge_training_sample_history(Some(&current.result), result);
            merge_progress_result_accumulations(Some(&current.result), result);
            merge_terminal_refusal(&update.status, &current.result, result);
            result.remove(crate::model_artifacts::provenance::MODEL_PROVENANCE_KEY);
            if current.job_type == JobType::ImageAiAnalysis {
                if update.status == JobStatus::Completed {
                    let result: crate::image_ai_analysis::AnalysisResult =
                        serde_json::from_value(Value::Object(result.clone())).map_err(|error| {
                            JobsStoreError::InvalidResultItem(error.to_string())
                        })?;
                    result
                        .validate(
                            current.project_id.as_deref().unwrap_or_default(),
                            &current.id,
                        )
                        .map_err(|error| JobsStoreError::InvalidResultItem(error.to_string()))?;
                }
            } else if let Some(provenance) = current
                .extra
                .get(crate::model_artifacts::provenance::MODEL_PROVENANCE_KEY)
            {
                result.insert(
                    crate::model_artifacts::provenance::MODEL_PROVENANCE_KEY.to_owned(),
                    provenance.clone(),
                );
            }
        }
        let replay_expected: Option<String> = transaction.query_row(
            "select exact_replay_expected_json from jobs where id = ?1",
            params![job_id],
            |row| row.get(0),
        )?;
        if update.status == JobStatus::Completed && replay_expected.is_some() && receipt.is_none() {
            return Err(JobsStoreError::ReplayUnavailable(
                crate::execution_receipt::ReplayUnavailable::new(
                    "completed_report_missing",
                    "executionReceipt",
                ),
            ));
        }
        let execution_receipt_json = if let Some(receipt) = receipt {
            if update.status != JobStatus::Completed {
                return Err(JobsStoreError::InvalidResultItem(
                    "execution receipt requires completed status".into(),
                ));
            }
            let (stored_secret, frozen_digest, accepted_backend, source_route_json): (
                Option<String>,
                Option<String>,
                Option<String>,
                Option<String>,
            ) = transaction.query_row(
                "select execution_claim_capability, execution_claim_binding_sha256,
                            execution_claim_backend, execution_claim_source_route_json
                       from jobs where id = ?1",
                params![job_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )?;
            let (Some(stored_secret), Some(submitted_secret), Some(frozen_digest)) =
                (stored_secret, capability, frozen_digest)
            else {
                return Err(JobsStoreError::NotJobOwner {
                    job_id: job_id.to_owned(),
                });
            };
            if stored_secret.len() != submitted_secret.len()
                || !bool::from(stored_secret.as_bytes().ct_eq(submitted_secret.as_bytes()))
            {
                return Err(JobsStoreError::NotJobOwner {
                    job_id: job_id.to_owned(),
                });
            }
            let assigned_gpu = current.assigned_gpu.as_deref().ok_or_else(|| {
                JobsStoreError::InvalidResultItem("execution route is not assigned".into())
            })?;
            let portable_binding = Self::read_portable_binding(&transaction, job_id)?;
            let accepted_backend = accepted_backend.ok_or_else(|| {
                JobsStoreError::InvalidResultItem("accepted backend is absent".into())
            })?;
            let accepted_source_route: Option<Value> = source_route_json
                .as_deref()
                .map(serde_json::from_str)
                .transpose()?;
            let current_digest = execution_binding_sha256(
                &current,
                assigned_gpu,
                &portable_binding,
                &accepted_backend,
                &accepted_source_route,
            )?;
            if current_digest != frozen_digest {
                return Err(JobsStoreError::InvalidResultItem(
                    "accepted execution binding changed after claim".into(),
                ));
            }
            let result = result.as_ref().ok_or_else(|| {
                JobsStoreError::InvalidResultItem("completed execution result is absent".into())
            })?;
            crate::execution_receipt::validate_worker_receipt(receipt, result)
                .map_err(|error| JobsStoreError::InvalidResultItem(error.reason))?;
            // The claim's backend selects a worker and its frozen source route. Audio jobs are
            // dispatched through that runtime's dedicated Candle audio catalog on every platform,
            // including Mac workers whose image/video route is MLX. The provider report names
            // Candle, with the actual compute device recorded separately in the report.
            let expected_execution_backend = match (&current.job_type, accepted_backend.as_str()) {
                (JobType::AudioGenerate, "mlx" | "candle" | "cpu") => "candle",
                _ => accepted_backend.as_str(),
            };
            if std::iter::once(&receipt.execution)
                .chain(
                    receipt
                        .outputs
                        .iter()
                        .filter_map(|output| output.execution.as_ref()),
                )
                .chain(receipt.stages.iter().map(|stage| &stage.execution))
                .any(|execution| {
                    execution.get("state").and_then(Value::as_str) == Some("resolved")
                        && execution
                            .pointer("/identity/backend")
                            .and_then(Value::as_str)
                            != Some(expected_execution_backend)
                })
            {
                return Err(JobsStoreError::InvalidResultItem(
                    "completed report backend differs from the claimed route".into(),
                ));
            }
            let trusted = crate::execution_receipt::TrustedExecutionReceipt {
                version: crate::execution_receipt::EXECUTION_RECEIPT_VERSION,
                job_id: job_id.to_owned(),
                job_type: current.job_type.as_str().to_owned(),
                worker_id: current.worker_id.clone().unwrap_or_default(),
                attempt_id: crate::execution_receipt::capability_id(&stored_secret),
                accepted_backend,
                accepted_device: assigned_gpu.to_owned(),
                accepted_source_route,
                inference_revision: crate::inference_provenance::INFERENCE_REVISION.to_owned(),
                accepted_binding_sha256: frozen_digest,
                accepted_result_sha256: crate::execution_receipt::json_sha256(&Value::Object(
                    result.clone(),
                ))?,
                execution: receipt.execution.clone(),
                outputs: receipt.outputs.clone(),
                stages: receipt.stages.clone(),
                low_res_start: receipt.low_res_start.clone(),
                chained_denoise_passes: receipt.chained_denoise_passes.clone(),
            };
            if let Some(encoded) = replay_expected.as_deref() {
                let expected: crate::execution_receipt::TrustedExecutionReceipt =
                    serde_json::from_str(encoded)?;
                if expected.low_res_start.is_some()
                    || trusted.low_res_start.is_some()
                    || expected.chained_denoise_passes.is_some()
                    || trusted.chained_denoise_passes.is_some()
                {
                    crate::execution_receipt::verify_completed_exact_replay(&expected, &trusted)
                        .map_err(JobsStoreError::ReplayUnavailable)?;
                }
                if expected.accepted_backend != trusted.accepted_backend
                    || expected.accepted_device != trusted.accepted_device
                    || expected.accepted_source_route != trusted.accepted_source_route
                    || expected.inference_revision != trusted.inference_revision
                    || expected.execution != trusted.execution
                    || expected.stages != trusted.stages
                    || expected.low_res_start != trusted.low_res_start
                    || expected.chained_denoise_passes != trusted.chained_denoise_passes
                    || expected.outputs.len() != trusted.outputs.len()
                    || expected
                        .outputs
                        .iter()
                        .zip(&trusted.outputs)
                        .any(|(before, after)| {
                            before.output_index != after.output_index
                                || before.execution != after.execution
                                || before.artifact_sha256 != after.artifact_sha256
                        })
                {
                    return Err(JobsStoreError::ReplayUnavailable(
                        crate::execution_receipt::ReplayUnavailable::new(
                            "completed_execution_changed",
                            "executionReceipt",
                        ),
                    ));
                }
            }
            Some(dumps(&trusted)?)
        } else {
            None
        };
        let now = utc_now();
        let is_terminal = is_terminal_status(update.status.as_str());
        let completed_at = is_terminal.then_some(now.clone());
        let canceled_at = (update.status == JobStatus::Canceled).then_some(now.clone());
        let side_effects_pending = track_terminal_side_effects && is_terminal;
        let completion_event_pending = side_effects_pending
            && update.status == JobStatus::Completed
            && (crate::job_classification::classify_job_type(&current.job_type).execution_class
                == crate::job_classification::JobExecutionClass::GenerationLane
                || (crate::attempt_staging::is_staged_media_utility(&current.job_type)
                    && result.as_ref().is_some_and(|result| {
                        result.contains_key("personTrackWrite")
                            || result
                                .get("assetWrites")
                                .and_then(Value::as_array)
                                .is_some_and(|writes| !writes.is_empty())
                    })));
        let committed_attempt_value = is_terminal
            .then(|| {
                attempt_binding
                    .attempt_id
                    .map(str::to_owned)
                    .or_else(|| stored_attempt_id.clone())
            })
            .flatten();
        let finalization_key_value = is_terminal
            .then(|| attempt_binding.finalization_key.map(str::to_owned))
            .flatten();
        let committed_artifact_ids_value = if is_terminal {
            extract_ordered_artifact_ids(result.as_ref(), receipt)
                .map(|ids| dumps(&ids))
                .transpose()?
        } else {
            None
        };
        let committed_result_sha256_value = if is_terminal {
            update
                .result
                .as_ref()
                .map(|submitted| {
                    crate::execution_receipt::json_sha256(&Value::Object(submitted.clone()))
                })
                .transpose()?
        } else {
            None
        };
        let progress = update.progress.clamp(0.0, 1.0);
        // Peaks are clamped to 0..100 and persisted as a running max so a stale
        // progress report (lower sample) can't ratchet the peak down (sc-2086).
        let peak_memory = update
            .peak_gpu_memory_pct
            .map(|value| value.clamp(0.0, 100.0));
        let peak_load = update
            .peak_gpu_load_pct
            .map(|value| value.clamp(0.0, 100.0));
        let memory_warning_json = memory_warning.map(serde_json::to_string).transpose()?;
        transaction.execute(
            "
            update jobs
               set status = ?1,
                   stage = ?2,
                   progress = ?3,
                   message = ?4,
                   error = ?5,
                   result_json = coalesce(?6, result_json),
                   eta_seconds = ?7,
                   completed_at = coalesce(?8, completed_at),
                   canceled_at = coalesce(?9, canceled_at),
                   updated_at = ?10,
                   peak_gpu_memory_pct = case
                       when ?11 is null then peak_gpu_memory_pct
                       else max(coalesce(peak_gpu_memory_pct, 0), ?11)
                   end,
                   peak_gpu_load_pct = case
                       when ?12 is null then peak_gpu_load_pct
                       else max(coalesce(peak_gpu_load_pct, 0), ?12)
                   end,
                   backend = coalesce(backend, ?13),
                   progress_side_effects_pending = ?14,
                   progress_side_effects_retry_count = 0,
                   progress_side_effects_retry_at = 0,
                   execution_receipt_json = coalesce(?16, execution_receipt_json),
                   committed_attempt_id = coalesce(?17, committed_attempt_id),
                   finalization_key = coalesce(?18, finalization_key),
                   committed_artifact_ids_json = coalesce(?19, committed_artifact_ids_json),
                   completion_event_pending = ?20,
                   committed_result_sha256 = coalesce(?21, committed_result_sha256),
                   memory_warning_json = coalesce(?22, memory_warning_json)
             where id = ?15
            ",
            params![
                update.status.as_str(),
                update.stage.as_str(),
                progress,
                update.message,
                update.error,
                optional_dumps(result.as_ref())?,
                update.eta_seconds,
                completed_at,
                canceled_at,
                now,
                peak_memory,
                peak_load,
                update.backend,
                side_effects_pending,
                job_id,
                execution_receipt_json,
                committed_attempt_value,
                finalization_key_value,
                committed_artifact_ids_value,
                completion_event_pending,
                committed_result_sha256_value,
                memory_warning_json,
            ],
        )?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        if is_terminal {
            if let Some(worker_id) = &job.worker_id {
                transaction.execute(
                    "update workers set status = 'idle', current_job_id = null, last_seen_at = ?1 where id = ?2",
                    params![now, worker_id],
                )?;
            }
        }
        transaction.commit()?;
        Ok(ProgressUpdateOutcome {
            job,
            previous_status,
            applied: true,
            side_effects_pending,
            completion_event_pending,
        })
    }

    /// Re-check a durable terminal side-effect handoff immediately before the
    /// API performs external writes. The API serializes this check + work within
    /// one process; the database predicate preserves ownership across retries
    /// and process restarts.
    pub fn pending_terminal_progress_side_effects(
        &self,
        job_id: &str,
        worker_id: Option<&str>,
        status: JobStatus,
    ) -> JobsStoreResult<Option<JobSnapshot>> {
        let connection = self.open_connection()?;
        let current = self.get_job_on_connection(&connection, job_id)?;
        if current.status != status
            || !self.progress_side_effects_pending_on_connection(&connection, job_id)?
        {
            return Ok(None);
        }
        match (worker_id, current.worker_id.as_deref()) {
            (Some(reporter), Some(owner)) if reporter == owner => Ok(Some(current)),
            _ => Err(JobsStoreError::NotJobOwner {
                job_id: job_id.to_owned(),
            }),
        }
    }

    /// The batch that is due *now* — the shape production recovery wants.
    /// Resolving the instant here, rather than inside the query, is what lets
    /// [`Self::pending_terminal_progress_side_effect_job_ids_as_of`] be driven
    /// from a fixed instant; see it for the behavior and for why.
    pub fn pending_terminal_progress_side_effect_job_ids(
        &self,
        limit: usize,
    ) -> JobsStoreResult<Vec<String>> {
        self.pending_terminal_progress_side_effect_job_ids_as_of(now_unix_seconds(), limit)
    }

    /// Return a bounded batch of terminal jobs whose API-owned side effects or
    /// deferred completion notifications still need recovery, judging dueness as
    /// of `as_of` (Unix seconds) instead of the wall clock.
    pub fn pending_terminal_progress_side_effect_job_ids_as_of(
        &self,
        as_of: i64,
        limit: usize,
    ) -> JobsStoreResult<Vec<String>> {
        let connection = self.open_connection()?;
        // This runs every second. Written as one `pending = 1 or completion_pending = 1` filter,
        // neither partial index applies and SQLite walks every terminal row (80-100 ms on a
        // 30k-job queue, to find none). Each arm here is a range search of its own partial index;
        // `indexed by` is required, as the planner otherwise still prefers the status index. A
        // row pending on both arms appears once: `union` drops the duplicate.
        let mut statement = connection.prepare(&format!(
            "select id from (
                 select id, progress_side_effects_retry_at as retry_at, updated_at
                   from jobs indexed by idx_jobs_pending_side_effect_retry
                  where progress_side_effects_pending = 1
                    and status in ({terminal})
                    and progress_side_effects_retry_at <= ?1
                 union
                 select id, progress_side_effects_retry_at as retry_at, updated_at
                   from jobs indexed by idx_jobs_pending_completion_event_retry
                  where completion_event_pending = 1
                    and status in ({terminal})
                    and progress_side_effects_retry_at <= ?1
             )
              order by retry_at asc, updated_at asc, id asc
              limit ?2",
            terminal = terminal_statuses_sql(),
        ))?;
        let ids = statement
            .query_map(
                params![as_of, i64::try_from(limit).unwrap_or(i64::MAX)],
                |row| row.get(0),
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ids)
    }

    /// Persist a bounded retry after one terminal side-effect or post-commit
    /// completion notification attempt fails. Moving the row's due time forward
    /// rotates it out of the current batch, while the durable count makes the
    /// exponential backoff survive restart.
    pub fn defer_pending_terminal_progress_side_effects(
        &self,
        job_id: &str,
    ) -> JobsStoreResult<bool> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let retry_count = transaction
            .query_row(
                "select progress_side_effects_retry_count
                   from jobs
                  where id = ?1
                    and (progress_side_effects_pending = 1 or completion_event_pending = 1)",
                params![job_id],
                |row| row.get::<_, i64>(0),
            )
            .optional()?;
        let Some(retry_count) = retry_count else {
            transaction.commit()?;
            return Ok(false);
        };
        let next_retry_count = retry_count.max(0).saturating_add(1);
        let exponent = u32::try_from(next_retry_count.saturating_sub(1))
            .unwrap_or(u32::MAX)
            .min(16);
        let delay = PROGRESS_SIDE_EFFECT_RETRY_BASE_SECONDS
            .saturating_mul(1_i64.checked_shl(exponent).unwrap_or(i64::MAX))
            .min(PROGRESS_SIDE_EFFECT_RETRY_MAX_SECONDS);
        let retry_at = now_unix_seconds().saturating_add(delay);
        let changed = transaction.execute(
            "update jobs
                set progress_side_effects_retry_count = ?1,
                    progress_side_effects_retry_at = ?2
              where id = ?3
                and (progress_side_effects_pending = 1 or completion_event_pending = 1)",
            params![next_retry_count, retry_at, job_id],
        )?;
        transaction.commit()?;
        Ok(changed == 1)
    }

    /// Replace an accepted progress report's result with its post-acceptance
    /// augmentation (catalog registration / persisted asset sidecars). The
    /// compare-and-swap guards prevent a slower request from overwriting a
    /// competing status or result update that committed in the meantime.
    pub fn replace_job_result_after_progress(
        &self,
        job_id: &str,
        worker_id: Option<&str>,
        status: JobStatus,
        expected_result: &Map<String, Value>,
        result: &Map<String, Value>,
        clear_terminal_side_effects: bool,
    ) -> JobsStoreResult<JobSnapshot> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = self.get_job_on_connection(&transaction, job_id)?;
        if current.worker_id.as_deref() != worker_id
            || current.status != status
            || &current.result != expected_result
        {
            return Ok(current);
        }
        transaction.execute(
            "update jobs
                set result_json = ?1,
                    updated_at = ?2,
                    progress_side_effects_pending =
                      case when ?3 then 0 else progress_side_effects_pending end,
                    progress_side_effects_retry_count =
                      case when ?3 then 0 else progress_side_effects_retry_count end,
                    progress_side_effects_retry_at =
                      case when ?3 then 0 else progress_side_effects_retry_at end
              where id = ?4",
            params![
                dumps(result)?,
                utc_now(),
                clear_terminal_side_effects,
                job_id
            ],
        )?;
        let job = self.get_job_on_connection(&transaction, job_id)?;
        transaction.commit()?;
        Ok(job)
    }

    /// Fail a winning terminal report whose required movie files cannot be published. Deliver
    /// the resulting failed event from the same outbox.
    pub fn fail_movie_publication(
        &self,
        expected: &JobSnapshot,
        detail: &str,
    ) -> JobsStoreResult<JobSnapshot> {
        let mut guard = self.lock.lock();
        let connection = self.write_connection(&mut guard)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = self.get_job_on_connection(&transaction, &expected.id)?;
        if current.status != JobStatus::Completed
            || current.worker_id != expected.worker_id
            || current.result != expected.result
            || !self.progress_side_effects_pending_on_connection(&transaction, &expected.id)?
        {
            return Ok(current);
        }
        transaction.execute(
            "update jobs set status = 'failed', stage = 'failed', message = ?1, error = ?1, \
                    result_json = '{}', execution_receipt_json = null, updated_at = ?2, \
                    progress_side_effects_pending = 0, progress_side_effects_retry_count = 0, \
                    progress_side_effects_retry_at = 0, completion_event_pending = 1 \
              where id = ?3",
            params![detail, utc_now(), expected.id],
        )?;
        let job = self.get_job_on_connection(&transaction, &expected.id)?;
        transaction.commit()?;
        Ok(job)
    }

    fn progress_side_effects_pending_on_connection(
        &self,
        connection: &Connection,
        job_id: &str,
    ) -> JobsStoreResult<bool> {
        connection
            .query_row(
                "select progress_side_effects_pending from jobs where id = ?1",
                params![job_id],
                |row| row.get::<_, bool>(0),
            )
            .optional()?
            .ok_or_else(|| JobsStoreError::NotFound(job_id.to_owned()))
    }

    fn completion_event_pending_on_connection(
        &self,
        connection: &Connection,
        job_id: &str,
    ) -> JobsStoreResult<bool> {
        connection
            .query_row(
                "select completion_event_pending from jobs where id = ?1",
                params![job_id],
                |row| row.get::<_, bool>(0),
            )
            .optional()?
            .ok_or_else(|| JobsStoreError::NotFound(job_id.to_owned()))
    }

    pub fn list_workers(&self) -> JobsStoreResult<Vec<WorkerSnapshot>> {
        // Read-only single-SELECT: no write mutex, relies on WAL reader isolation
        // (sc-8950 / F-148 — see list_jobs for the full rationale).
        let connection = self.open_connection()?;
        let mut statement = connection.prepare(&format!(
            "select {WORKER_SNAPSHOT_COLUMNS} from workers order by gpu_id, id"
        ))?;
        let workers = collect_workers(statement.query_map([], row_to_worker)?)?;
        Ok(workers)
    }

    pub fn get_worker(&self, worker_id: &str) -> JobsStoreResult<WorkerSnapshot> {
        // Read-only single-SELECT: no write mutex, relies on WAL reader isolation
        // (sc-8950 / F-148 — see list_jobs for the full rationale).
        let connection = self.open_connection()?;
        self.get_worker_on_connection(&connection, worker_id)
    }

    pub fn queue_summary(&self) -> JobsStoreResult<QueueSummary> {
        // Read-only aggregate: several SELECTs (per-status counts + active jobs +
        // workers), no writes, so it takes NO write mutex and relies on WAL
        // reader isolation like the other reads (sc-8950 / F-148). The counts and
        // active-jobs queries run on one connection and list_workers opens its
        // own; a writer committing between them can only make the snapshot a hair
        // fresher, never inconsistent for the operator's queue view. (Before
        // sc-8950 this method took the mutex and had to hoist list_workers out
        // first to dodge a self-deadlock on the non-reentrant mutex; dropping the
        // mutex removes that hazard entirely.)
        let workers = self.list_workers()?;
        let connection = self.open_connection()?;

        // Per-status counts over the WHOLE table — never a capped/newest-N sample.
        // Filtering an already-capped list silently undercounts once a project
        // exceeds the cap (sc-4208 / F-CORE-4). Seed every known status at 0 so
        // the map shape is stable for callers regardless of what rows exist.
        let mut counts = JOB_STATUSES
            .iter()
            .map(|status| (parse_string_enum::<JobStatus>(status), 0u32))
            .collect::<std::collections::BTreeMap<_, _>>();
        // Cleared jobs (sc-12231, issue #1556) are excluded from the operator's
        // status counts too, matching `list_jobs` — a cleared "completed" run must
        // not keep inflating the completed badge after the user tidied the queue.
        let mut statement = connection.prepare(queue_summary_counts_sql())?;
        let rows = statement.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })?;
        for row in rows {
            let (status, count) = row?;
            // Writes are constrained to JOB_STATUSES so the seeded entry exists;
            // or_insert keeps an unexpected value counted rather than dropped.
            *counts
                .entry(parse_string_enum::<JobStatus>(&status))
                .or_insert(0) += u32::try_from(count).unwrap_or(u32::MAX);
        }

        // Active (non-terminal, includes `queued`) jobs come from a dedicated
        // uncapped query so an old still-queued/running job can't fall out of the
        // newest-N window and become invisible to the operator.
        let mut statement = connection.prepare(queue_summary_active_jobs_sql())?;
        let active_jobs = collect_jobs(statement.query_map([], row_to_job)?)?;

        Ok(QueueSummary {
            counts,
            active_jobs,
            workers,
            max_job_attempts: MAX_JOB_ATTEMPTS,
            extra: Default::default(),
        })
    }

    /// Borrow the store's single long-lived write connection, lazily opening it
    /// on first use (sc-11202 / F-025). The caller must already hold the write
    /// mutex (`guard` is its contents), so the returned `&mut Connection` is only
    /// ever reachable by one thread at a time. The WAL/busy_timeout/foreign_keys
    /// pragmas are established once, when the connection first opens; subsequent
    /// writes skip the per-op `Connection::open` + pragma round-trip entirely.
    fn write_connection<'a>(
        &self,
        guard: &'a mut Option<Connection>,
    ) -> JobsStoreResult<&'a mut Connection> {
        if guard.is_none() {
            *guard = Some(self.open_connection()?);
        }
        Ok(guard
            .as_mut()
            .expect("write connection was just initialized"))
    }

    fn probe_maintenance<T>(
        &self,
        inspect: impl FnOnce(&Connection) -> JobsStoreResult<T>,
    ) -> JobsStoreResult<T> {
        let mut probe = self.maintenance_probe.lock();
        if probe.is_none() {
            *probe = Some(self.open_connection()?);
        }
        inspect(probe.as_ref().expect("maintenance probe was just opened"))
    }

    /// Whether any live worker was last seen before `cutoff`, read without the write lock.
    fn any_worker_stale(&self, cutoff: &str) -> JobsStoreResult<bool> {
        self.probe_maintenance(|connection| {
            Ok(connection
                .prepare_cached(
                    "select exists (select 1 from workers where status != 'offline' and last_seen_at < ?1)",
                )?
                .query_row(params![cutoff], |row| row.get(0))?)
        })
    }

    fn open_connection(&self) -> JobsStoreResult<Connection> {
        if let Some(parent) = self.db_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let connection = Connection::open(&self.db_path)?;
        crate::store_util::configure_connection(
            &connection,
            crate::store_util::Profile::Jobs {
                database_path: &self.db_path,
            },
        )?;
        if self.busy_timeout != crate::store_util::SQLITE_BUSY_TIMEOUT {
            connection.busy_timeout(self.busy_timeout)?;
        }
        Ok(connection)
    }

    fn create_job_on_connection(
        &self,
        connection: &Connection,
        request: CreateJob,
        job_id: Option<String>,
        provenance: Option<&Value>,
        from_image_editor: bool,
    ) -> JobsStoreResult<JobSnapshot> {
        let requested_gpu = normalize_requested_gpu(&request.requested_gpu);
        if job_requires_gpu(&request.job_type) && requested_gpu == "cpu" {
            return Err(JobsStoreError::InvalidRequestedGpu(format!(
                "{} jobs cannot target CPU workers. Choose auto or a GPU id.",
                request.job_type.as_str()
            )));
        }
        let mut request = request;
        if request
            .payload
            .contains_key(crate::project_store::LONG_VIDEO_RUN_ID_KEY)
        {
            let project_id = request.project_id.as_deref().ok_or_else(|| {
                JobsStoreError::InvalidResultItem(
                    "Select a project for Continuous video.".to_owned(),
                )
            })?;
            if request.job_type != JobType::VideoGenerate
                || request
                    .payload
                    .get("projectId")
                    .is_some_and(|value| value.as_str() != Some(project_id))
            {
                return Err(JobsStoreError::InvalidResultItem(
                    "A Continuous video job must stay in its owning project.".to_owned(),
                ));
            }
            request
                .payload
                .insert("projectId".to_owned(), serde_json::json!(project_id));
        }
        if request.job_type == JobType::ModelImport {
            // Overwrite any raw caller field, and issue a new capability for every retry or
            // duplicate. An import's recovery commitment deliberately excludes this proof.
            mint_import_claim_capability(&mut request.payload)?;
        }
        let now = utc_now();
        let job_id = match job_id {
            Some(job_id) => job_id,
            None => {
                // sc-4209 / sc-8888 (F-086): pull the id from the OS CSPRNG via the
                // shared `random_hex` helper instead of a per-call SQLite
                // `hex(randomblob(16))`, which turned id generation into a SQLite
                // failure surface. `random_hex` fails only if the OS CSPRNG does;
                // fold that into `Io` so the caller's error type is unchanged.
                let job_hex = random_hex(16).map_err(|error| {
                    JobsStoreError::Io(std::io::Error::other(error.to_string()))
                })?;
                format!("job_{job_hex}")
            }
        };
        // Status and stage move in lockstep, and the waiting message reflects which API-owned
        // gate the job is behind before a worker ever sees it.
        let initial_status = request.initial_status_str()?;
        let initial_message = match initial_status {
            "pending_caption" => "Preparing the prompt before dispatch.",
            "pending_workflow" => "Creating the source image before vectorization.",
            "pending_verification" => "Verifying model files.",
            _ => "Waiting for an available worker.",
        };
        let automatically_prioritized = from_image_editor || is_language_model_job(&request);
        let claim_facts = ClaimRoutingFacts::from_parts(&request.job_type, &request.payload);
        let memory_warning_json = request
            .memory_warning
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;
        connection.execute(
            "
            insert into jobs (
              id, type, status, queue_rank, project_id, project_name, payload_json, result_json,
              requested_gpu, claim_facts_version, claim_mlx_eligible, claim_candle_eligible,
              claim_candle_pose_reject, claim_training_mlx_only, claim_seedvr2_upscale,
              claim_required_capability, claim_real_training, claim_model_key_1,
              claim_model_key_2, claim_model_key_3, claim_model_key_4, claim_requires_nvfp4,
              progress, stage, message, attempts, source_job_id, duplicate_of_job_id,
              created_at, updated_at, model_provenance_json, memory_warning_json,
              model_verification_next
            ) values (
              ?1, ?2, ?12,
              case when ?13 != 0
                   then (select coalesce(max(queue_rank), 0) + 1 from jobs)
                   else 0 end,
              ?3, ?4, ?5, '{}', ?6,
              ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?27,
              0, ?12, ?7, ?8, ?9, ?10, ?11, ?11, ?26, ?28,
              case when ?12 = 'pending_verification' then 'queued' end
            )
            ",
            params![
                job_id,
                request.job_type.as_str(),
                request.project_id,
                request.project_name,
                dumps(&request.payload)?,
                requested_gpu,
                initial_message,
                request.attempts,
                request.source_job_id,
                request.duplicate_of_job_id,
                now,
                initial_status,
                i64::from(automatically_prioritized),
                CLAIM_ROUTING_FACTS_VERSION,
                i64::from(claim_facts.mlx_eligible),
                i64::from(claim_facts.candle_eligible),
                i64::from(claim_facts.candle_pose_reject),
                i64::from(claim_facts.training_mlx_only),
                i64::from(claim_facts.seedvr2_upscale),
                claim_facts.required_capability.as_str(),
                i64::from(claim_facts.real_training),
                claim_facts.model_key(0),
                claim_facts.model_key(1),
                claim_facts.model_key(2),
                claim_facts.model_key(3),
                optional_dumps(provenance)?,
                i64::from(claim_facts.requires_nvfp4),
                memory_warning_json,
            ],
        )?;
        self.get_job_on_connection(connection, &job_id)
    }

    fn list_jobs_by_status_on_connection(
        &self,
        connection: &Connection,
        statuses: &[&str],
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        // One prepared statement + one table scan instead of preparing and
        // executing `where status = ?` once per status (sc-8896 / F-094). The
        // status list is quoted from the caller-provided `&[&str]` — always
        // crate constants (e.g. ACTIVE_STATUSES), never user input — so direct
        // interpolation is safe, matching active_statuses_sql()'s rationale.
        // The old per-status loop returned rows grouped by status in the input
        // order with no intra-group ordering; the single caller
        // (mark_interrupted_on_startup) uses only the ids, so ordering is not
        // load-bearing. We add an explicit `order by created_at desc` anyway to
        // make the result deterministic and consistent with list_jobs/queue
        // reads rather than leaving it to SQLite's unspecified row order.
        if statuses.is_empty() {
            return Ok(Vec::new());
        }
        let status_list = status_sql_list(statuses);
        let mut statement = connection.prepare(&format!(
            "select * from jobs where status in ({status_list}) order by created_at desc"
        ))?;
        let jobs = collect_jobs(statement.query_map([], row_to_job)?)?;
        Ok(jobs)
    }

    /// Active jobs that cannot still belong to a separately hosted worker after an API restart.
    /// Keep this predicate identical to the guarded UPDATE in [`Self::mark_interrupted_on_startup`]
    /// so the snapshots returned for SSE publication are exactly the rows the transaction changed.
    fn list_startup_stranded_active_jobs_on_connection(
        &self,
        connection: &Connection,
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        let mut statement = connection.prepare(&format!(
            "select jobs.* from jobs
              where jobs.status in ({active})
                and not exists (
                    select 1 from workers
                     where workers.id = jobs.worker_id
                       and workers.status = 'busy'
                       and workers.current_job_id = jobs.id
                )
              order by jobs.created_at desc",
            active = active_statuses_sql()
        ))?;
        let jobs = collect_jobs(statement.query_map([], row_to_job)?)?;
        Ok(jobs)
    }

    fn active_jobs_for_workers(
        &self,
        connection: &Connection,
        worker_ids: &[String],
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        if worker_ids.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = placeholders_from(1, worker_ids.len());
        let mut statement = connection.prepare(&format!(
            "
            select * from jobs
             where worker_id in ({placeholders})
               and status in ({active})
            ",
            active = active_statuses_sql()
        ))?;
        let jobs = collect_jobs(statement.query_map(
            params_from_iter(worker_ids.iter().map(String::as_str)),
            row_to_job,
        )?)?;
        Ok(jobs)
    }

    fn workers_by_ids(
        &self,
        connection: &Connection,
        worker_ids: &[String],
    ) -> JobsStoreResult<Vec<WorkerSnapshot>> {
        if worker_ids.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = placeholders_from(1, worker_ids.len());
        let mut statement = connection.prepare(&format!(
            "select {WORKER_SNAPSHOT_COLUMNS} from workers where id in ({placeholders}) order by gpu_id, id"
        ))?;
        let workers = collect_workers(statement.query_map(
            params_from_iter(worker_ids.iter().map(String::as_str)),
            row_to_worker,
        )?)?;
        Ok(workers)
    }

    /// Load a batch of jobs with one JSON-table join, then restore the caller's
    /// id ordering. One JSON bind avoids SQLite's variable limit for large bulk
    /// transitions while retaining the single-query behavior.
    fn jobs_by_ids(
        &self,
        connection: &Connection,
        job_ids: &[String],
    ) -> JobsStoreResult<Vec<JobSnapshot>> {
        if job_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut statement = connection.prepare(
            "select jobs.* from jobs join json_each(?1) as requested on jobs.id = requested.value",
        )?;
        let ids_json = dumps(job_ids)?;
        let jobs = collect_jobs(statement.query_map(params![ids_json], row_to_job)?)?;
        let mut by_id = jobs
            .into_iter()
            .map(|job| (job.id.clone(), job))
            .collect::<HashMap<_, _>>();
        job_ids
            .iter()
            .map(|job_id| {
                by_id
                    .remove(job_id)
                    .ok_or_else(|| JobsStoreError::NotFound(job_id.clone()))
            })
            .collect()
    }

    fn get_job_on_connection(
        &self,
        connection: &Connection,
        job_id: &str,
    ) -> JobsStoreResult<JobSnapshot> {
        connection
            .query_row(
                "select * from jobs where id = ?1",
                params![job_id],
                row_to_job,
            )
            .optional()?
            .ok_or_else(|| JobsStoreError::NotFound(job_id.to_owned()))
    }

    fn get_worker_on_connection(
        &self,
        connection: &Connection,
        worker_id: &str,
    ) -> JobsStoreResult<WorkerSnapshot> {
        connection
            .query_row(
                &format!("select {WORKER_SNAPSHOT_COLUMNS} from workers where id = ?1"),
                params![worker_id],
                row_to_worker,
            )
            .optional()?
            .ok_or_else(|| JobsStoreError::NotFound(worker_id.to_owned()))
    }
}

fn row_to_job(row: &Row<'_>) -> rusqlite::Result<JobSnapshot> {
    let id: String = row.get("id")?;
    let progress: f64 = row.get("progress")?;
    let eta_seconds: Option<f64> = row.get("eta_seconds")?;
    let peak_memory: Option<f64> = row.get("peak_gpu_memory_pct").ok().flatten();
    let peak_load: Option<f64> = row.get("peak_gpu_load_pct").ok().flatten();
    let backend: Option<String> = row.get("backend").ok().flatten();
    let memory_warning: Option<crate::admission::MemoryWarning> = row
        .get::<_, Option<String>>("memory_warning_json")
        .ok()
        .flatten()
        .and_then(|raw| serde_json::from_str(&raw).ok());
    let created_at: String = row.get("created_at")?;
    let started_at: Option<String> = row.get("started_at")?;
    let completed_at: Option<String> = row.get("completed_at")?;
    let elapsed_seconds = started_at
        .as_deref()
        .and_then(|started| elapsed_seconds(started, completed_at.as_deref()));
    let job_type: JobType = parse_string_enum(&row.get::<_, String>("type")?);
    let status: JobStatus = parse_string_enum(&row.get::<_, String>("status")?);
    let stored_payload = loads_object(row.get::<_, Option<String>>("payload_json")?.as_deref());
    let upgraded = crate::options::upgrade::upgrade_object(
        &stored_payload,
        crate::options::upgrade::request_carrier(
            if matches!(&job_type, JobType::ImageInterleave) {
                "interleave"
            } else {
                ""
            },
        ),
    );
    // Reading history must remain possible even when this binary cannot execute its schema.
    // Keep the stored payload intact and expose the typed refusal; dispatch also checks it.
    let (payload, upgrade_error) = match upgraded {
        Ok(payload) => (payload, None),
        Err(error) => (stored_payload, Some(error)),
    };
    let title = derive_job_title(&job_type, &payload);
    let revision = row.get::<_, i64>("revision").unwrap_or_default().max(0);
    let queue_rank = row.get::<_, i64>("queue_rank").unwrap_or_default().max(0);
    let mut extra = ExtraFields::default();
    if let Some(error) = upgrade_error {
        extra.insert(
            "optionsUpgradeError".to_owned(),
            serde_json::to_value(error).unwrap_or(Value::Null),
        );
    }
    extra.insert("revision".to_owned(), Value::from(revision));
    extra.insert("queueRank".to_owned(), Value::from(queue_rank));
    if status == JobStatus::Completed
        && matches!(job_type, JobType::ImageGenerate | JobType::ImageEdit)
    {
        // Only publish recorded support, never the private receipt/source route.
        // The POST uses the same validator, then checks live worker/source facts.
        let encoded: Option<String> = row.get("execution_receipt_json")?;
        let support = crate::request_validation::reject_retired_model_job(&job_type, &payload)
            .map_err(|refusal| {
                crate::execution_receipt::ReplayUnavailable::new(refusal.code, &refusal.field)
            })
            .and_then(|()| {
                validate_recorded_exact_replay(encoded.as_deref(), &id, &job_type, &payload)
            });
        extra.insert(
            "exactReplay".to_owned(),
            match support {
                Ok(_) => serde_json::json!({"supported": true}),
                Err(reason) => serde_json::json!({"supported": false, "reason": reason.reason}),
            },
        );
    }
    if let Some(encoded) = row.get::<_, Option<String>>("model_provenance_json")? {
        let provenance: Value = serde_json::from_str(&encoded).map_err(|error| {
            rusqlite::Error::FromSqlConversionFailure(
                0,
                rusqlite::types::Type::Text,
                Box::new(error),
            )
        })?;
        extra.insert(
            crate::model_artifacts::provenance::MODEL_PROVENANCE_KEY.to_owned(),
            provenance,
        );
    }
    Ok(JobSnapshot {
        id,
        job_type,
        status,
        project_id: row.get("project_id")?,
        project_name: row.get("project_name")?,
        payload,
        result: loads_object(row.get::<_, Option<String>>("result_json")?.as_deref()),
        requested_gpu: row.get("requested_gpu")?,
        assigned_gpu: row.get("assigned_gpu")?,
        worker_id: row.get("worker_id")?,
        progress: number_from_f64(progress),
        stage: parse_string_enum(&row.get::<_, String>("stage")?),
        message: row.get("message")?,
        error: row.get("error")?,
        eta_seconds: eta_seconds.map(number_from_f64),
        elapsed_seconds,
        attempts: row.get::<_, u32>("attempts")?,
        source_job_id: row.get("source_job_id")?,
        duplicate_of_job_id: row.get("duplicate_of_job_id")?,
        cancel_requested: row.get::<_, i64>("cancel_requested")? != 0,
        created_at,
        updated_at: row.get("updated_at")?,
        started_at,
        completed_at,
        canceled_at: row.get("canceled_at")?,
        last_heartbeat_at: row.get("last_heartbeat_at")?,
        peak_gpu_memory_pct: peak_memory.map(number_from_f64),
        peak_gpu_load_pct: peak_load.map(number_from_f64),
        backend,
        title,
        memory_warning,
        extra,
    })
}

struct RecordedExactReplay {
    receipt: crate::execution_receipt::TrustedExecutionReceipt,
    route: crate::model_artifacts::portable_binding::PortableRouteBinding,
}

// Both queue snapshots and replay creation use this recorded eligibility policy.
// The transaction additionally verifies stored bindings and live worker/source availability.
fn validate_recorded_exact_replay(
    encoded: Option<&str>,
    job_id: &str,
    job_type: &JobType,
    payload: &Map<String, Value>,
) -> Result<RecordedExactReplay, crate::execution_receipt::ReplayUnavailable> {
    use crate::execution_receipt::{
        require_deterministic_scope, require_image_seed_binding, require_provider_route_binding,
        ReplayUnavailable, TrustedExecutionReceipt, EXECUTION_RECEIPT_VERSION,
        SAME_DEVICE_PINNED_RUNTIME_SCOPE,
    };
    let encoded =
        encoded.ok_or_else(|| ReplayUnavailable::new("receipt_missing", "executionReceipt"))?;
    let receipt: TrustedExecutionReceipt = serde_json::from_str(encoded)
        .map_err(|_| ReplayUnavailable::new("receipt_changed", "executionReceipt"))?;
    if receipt.version != EXECUTION_RECEIPT_VERSION
        || receipt.job_id != job_id
        || receipt.job_type != job_type.as_str()
    {
        return Err(ReplayUnavailable::new(
            "receipt_changed",
            "executionReceipt",
        ));
    }
    require_deterministic_scope(&receipt, SAME_DEVICE_PINNED_RUNTIME_SCOPE)?;
    if receipt.inference_revision != crate::inference_provenance::INFERENCE_REVISION {
        return Err(ReplayUnavailable::new(
            "runtime_revision_changed",
            "inferenceRevision",
        ));
    }
    if !matches!(job_type, JobType::ImageGenerate | JobType::ImageEdit) {
        return Err(ReplayUnavailable::new(
            "replay_adapter_unavailable",
            "jobType",
        ));
    }
    require_image_seed_binding(&receipt, payload)?;
    let route = receipt
        .accepted_source_route
        .as_ref()
        .ok_or_else(|| ReplayUnavailable::new("source_route_missing", "source"))?;
    let route = serde_json::from_value::<
        crate::model_artifacts::portable_binding::PortableRouteBinding,
    >(route.clone())
    .map_err(|_| ReplayUnavailable::new("source_route_changed", "source"))?;
    require_provider_route_binding(&receipt, &route)?;
    Ok(RecordedExactReplay { receipt, route })
}

/// The durable, scalar header needed to rule out jobs that a worker cannot
/// possibly claim. Keeping this separate from [`JobSnapshot`] is the claim
/// path's scale boundary: queued rows that fail this header check never decode
/// either `payload_json` or `result_json`.
#[derive(Debug, Clone)]
struct ClaimCandidate {
    id: String,
    job_type: JobType,
    queue_rank: i64,
    requested_gpu: String,
    facts: ClaimRoutingFacts,
}

fn row_to_claim_candidate(row: &Row<'_>) -> rusqlite::Result<ClaimCandidate> {
    let job_type: JobType = parse_string_enum(&row.get::<_, String>("type")?);
    let model_keys = [
        row.get::<_, Option<String>>("claim_model_key_1")?,
        row.get::<_, Option<String>>("claim_model_key_2")?,
        row.get::<_, Option<String>>("claim_model_key_3")?,
        row.get::<_, Option<String>>("claim_model_key_4")?,
    ]
    .into_iter()
    .flatten()
    .collect();
    Ok(ClaimCandidate {
        id: row.get("id")?,
        job_type: job_type.clone(),
        queue_rank: row.get::<_, i64>("queue_rank")?.max(0),
        requested_gpu: row.get("requested_gpu")?,
        facts: ClaimRoutingFacts {
            job_type,
            mlx_eligible: row.get::<_, i64>("claim_mlx_eligible")? != 0,
            candle_eligible: row.get::<_, i64>("claim_candle_eligible")? != 0,
            candle_pose_reject: row.get::<_, i64>("claim_candle_pose_reject")? != 0,
            training_mlx_only: row.get::<_, i64>("claim_training_mlx_only")? != 0,
            seedvr2_upscale: row.get::<_, i64>("claim_seedvr2_upscale")? != 0,
            required_capability: row.get("claim_required_capability")?,
            real_training: row.get::<_, i64>("claim_real_training")? != 0,
            requires_nvfp4: row.get::<_, i64>("claim_requires_nvfp4")? != 0,
            model_keys,
        },
    })
}

fn collect_claim_candidates<F>(
    rows: rusqlite::MappedRows<'_, F>,
) -> JobsStoreResult<Vec<ClaimCandidate>>
where
    F: FnMut(&Row<'_>) -> rusqlite::Result<ClaimCandidate>,
{
    rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
}

/// Map a `generation_metrics` row to the contract struct (epic 10402). Reads
/// every metrics column by name, so it works both for a bare `select *` and for
/// the joined aggregate query (whose extra job-identity columns are aliased
/// `j_*` and ignored here).
fn row_to_generation_metrics(row: &Row<'_>) -> rusqlite::Result<GenerationMetrics> {
    let scheduler_shift: Option<f64> = row.get("scheduler_shift")?;
    let guidance_scale: Option<f64> = row.get("guidance_scale")?;
    let true_cfg_scale: Option<f64> = row.get("true_cfg_scale")?;
    let peak_memory_pct: Option<f64> = row.get("peak_memory_pct")?;
    let peak_gpu_load_pct: Option<f64> = row.get("peak_gpu_load_pct")?;
    let loras: Option<String> = row.get("loras_json")?;
    Ok(GenerationMetrics {
        model: row.get("model")?,
        quant_label: row.get("quant_label")?,
        quant_bits: row.get("quant_bits")?,
        source_codec: row.get("source_codec")?,
        execution_representation: row.get("execution_representation")?,
        veda_execution: row
            .get::<_, Option<String>>("veda_execution_json")?
            .map(|value| {
                serde_json::from_str(&value).map_err(|error| {
                    rusqlite::Error::FromSqlConversionFailure(
                        0,
                        rusqlite::types::Type::Text,
                        Box::new(error),
                    )
                })
            })
            .transpose()?,
        attention_execution: row
            .get::<_, Option<String>>("attention_execution_json")?
            .map(|value| {
                serde_json::from_str(&value).map_err(|error| {
                    rusqlite::Error::FromSqlConversionFailure(
                        0,
                        rusqlite::types::Type::Text,
                        Box::new(error),
                    )
                })
            })
            .transpose()?,
        sampler: row.get("sampler")?,
        scheduler: row.get("scheduler")?,
        scheduler_shift: scheduler_shift.map(number_from_f64),
        steps: row.get("steps")?,
        image_count: row.get("image_count")?,
        guidance_scale: guidance_scale.map(number_from_f64),
        true_cfg_scale: true_cfg_scale.map(number_from_f64),
        guidance_method: row.get("guidance_method")?,
        use_pid: row.get("use_pid")?,
        pid_target: row.get("pid_target")?,
        width: row.get("width")?,
        height: row.get("height")?,
        seed: row.get("seed")?,
        loras: loras.and_then(|value| serde_json::from_str(&value).ok()),
        load_ms: row.get::<_, Option<i64>>("load_ms")?.map(unsigned_int),
        sample_ms: row.get::<_, Option<i64>>("sample_ms")?.map(unsigned_int),
        decode_ms: row.get::<_, Option<i64>>("decode_ms")?.map(unsigned_int),
        total_ms: row.get::<_, Option<i64>>("total_ms")?.map(unsigned_int),
        peak_memory_bytes: row
            .get::<_, Option<i64>>("peak_memory_bytes")?
            .map(unsigned_int),
        peak_memory_pct: peak_memory_pct.map(number_from_f64),
        peak_gpu_load_pct: peak_gpu_load_pct.map(number_from_f64),
        backend: row.get("backend")?,
        extra: Default::default(),
    })
}

/// Map a joined aggregate row (metrics + `j_*`-aliased job identity) to a
/// `GenerationMetricsRow` for the `GET /api/v1/metrics` feed (epic 10402).
fn row_to_generation_metrics_row(row: &Row<'_>) -> rusqlite::Result<GenerationMetricsRow> {
    Ok(GenerationMetricsRow {
        job_id: row.get("job_id")?,
        job_type: parse_string_enum(&row.get::<_, String>("j_type")?),
        status: parse_string_enum(&row.get::<_, String>("j_status")?),
        project_id: row.get("j_project_id")?,
        created_at: row.get("j_created_at")?,
        metrics: row_to_generation_metrics(row)?,
    })
}

/// Server-side derivation of the human-readable job title surfaced in the
/// queue and WorkerProgressCard (sc-2087). Mirrors the Job Title table in
/// docs/design/worker-progress-card.md. Returns None for types where the
/// payload doesn't carry a meaningful subject — the frontend then falls back
/// to its own derivation, keeping the queue from ever showing only a raw job
/// id as the row identifier.
fn derive_job_title(job_type: &JobType, payload: &Map<String, Value>) -> Option<String> {
    /// Find the first string value at any of the candidate keys.
    fn first_str<'a>(payload: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
        keys.iter()
            .find_map(|key| payload.get(*key).and_then(Value::as_str))
            .filter(|value| !value.trim().is_empty())
    }
    /// Truncate a prompt to ~max chars on a word boundary, append an ellipsis
    /// when truncated. Mirrors the JS helper in WorkerProgressCard.jsx.
    fn truncate_prompt(prompt: &str, max: usize) -> String {
        if prompt.len() <= max {
            return prompt.to_owned();
        }
        // `max` is a byte budget. Prompts are arbitrary user text (CJK, emoji,
        // accents), so slicing at a raw byte index can land mid-way through a
        // multi-byte UTF-8 char and panic. Cut at the largest char boundary at
        // or below `max`, keeping the byte-budget intent while never panicking.
        let boundary = (0..=max)
            .rev()
            .find(|&i| prompt.is_char_boundary(i))
            .unwrap_or(0);
        let mut cut = prompt[..boundary].to_owned();
        if let Some(space) = cut.rfind(' ') {
            if space > (max * 6) / 10 {
                cut.truncate(space);
            }
        }
        format!("{}…", cut.trim_end())
    }

    match job_type {
        JobType::LoraTrain => {
            let subject = first_str(payload, &["loraName", "outputName", "targetName", "loraId"])
                .map(str::to_owned)
                .or_else(|| {
                    payload
                        .get("plan")
                        .and_then(|plan| plan.get("output"))
                        .and_then(|output| output.get("loraId"))
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| "(unnamed LoRA)".to_owned());
            Some(format!("Training Run — {subject}"))
        }
        JobType::ControlTraining => {
            let subject = first_str(payload, &["loraName", "outputName", "targetName"])
                .map(str::to_owned)
                .or_else(|| {
                    payload
                        .get("plan")
                        .and_then(|plan| plan.get("output"))
                        .and_then(|output| output.get("loraId"))
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| "(unnamed control branch)".to_owned());
            Some(format!("ControlNet Training — {subject}"))
        }
        JobType::TrainingCaption => {
            let subject = first_str(payload, &["datasetName", "datasetId"])
                .unwrap_or("(unnamed dataset)")
                .to_owned();
            Some(format!("Dataset Captioning — {subject}"))
        }
        JobType::ImageAiAnalysis => Some("Analyze for AI".to_owned()),
        JobType::DatasetParquetImport => {
            let subject = first_str(payload, &["datasetName", "datasetId"])
                .unwrap_or("(unnamed dataset)")
                .to_owned();
            Some(format!("Parquet Dataset Import - {subject}"))
        }
        JobType::DatasetAnalysis => {
            let subject = first_str(payload, &["datasetName", "datasetId"])
                .unwrap_or("(unnamed dataset)")
                .to_owned();
            Some(format!("Dataset Analysis — {subject}"))
        }
        JobType::CatalogAnalysis => {
            let subject = first_str(payload, &["catalogName", "catalogId"])
                .unwrap_or("(unnamed catalog)")
                .to_owned();
            Some(format!("Catalog Analysis - {subject}"))
        }
        JobType::DatasetUpscale => {
            let subject = first_str(payload, &["datasetName", "datasetId"])
                .unwrap_or("(unnamed dataset)")
                .to_owned();
            Some(format!("Upscaling Dataset Images — {subject}"))
        }
        JobType::DatasetFaceAnalysis => {
            let subject = first_str(payload, &["datasetName", "datasetId"])
                .unwrap_or("(unnamed dataset)")
                .to_owned();
            Some(format!("Dataset Face Analysis — {subject}"))
        }
        JobType::DatasetSubjectMask => {
            let subject = first_str(payload, &["datasetName", "datasetId"])
                .unwrap_or("(unnamed dataset)")
                .to_owned();
            Some(format!("Subject Masks — {subject}"))
        }
        JobType::DatasetBatchDescribe => {
            let subject = first_str(payload, &["datasetName", "datasetId"])
                .unwrap_or("(unnamed dataset)")
                .to_owned();
            Some(format!("Describe Dataset Images — {subject}"))
        }
        JobType::FaceLikenessCompare => {
            // sc-4415: compare a candidate asset to a source identity reference. The candidate is the
            // user-facing subject of the row; fall back to a plain label when the payload omits it.
            let subject =
                first_str(payload, &["candidateName", "candidateAssetId"]).unwrap_or("(image)");
            Some(format!("Compare Likeness — {subject}"))
        }
        JobType::RefModCreate => {
            // SW-6056: the RefMod's name is the user-facing subject of a creation row.
            let subject = payload
                .get("recipe")
                .and_then(|recipe| recipe.get("name"))
                .and_then(Value::as_str)
                .filter(|name| !name.trim().is_empty())
                .unwrap_or("(unnamed RefMod)");
            Some(format!("Create RefMod — {subject}"))
        }
        JobType::RefModBatchCreate => {
            // SW-6061: a batch row names how many RefMods it creates and the first one.
            let items = payload.get("items").and_then(Value::as_array);
            let count = items.map_or(0, Vec::len);
            let first = items
                .and_then(|items| items.first())
                .and_then(|item| item.get("recipe"))
                .and_then(|recipe| recipe.get("name"))
                .and_then(Value::as_str)
                .filter(|name| !name.trim().is_empty())
                .unwrap_or("(unnamed RefMod)");
            Some(match count {
                0 | 1 => format!("Create RefMods — {first}"),
                _ => format!("Create RefMods — {first} and {} more", count - 1),
            })
        }
        JobType::ImageGenerate
        | JobType::ImageEdit
        | JobType::ImageVqa
        | JobType::ImageInterleave => {
            // Character Turnaround override: a character generation has
            // characterId + characterName on the payload.
            if payload.get("characterId").and_then(Value::as_str).is_some() {
                if let Some(name) = first_str(payload, &["characterName"]) {
                    return Some(format!("Character Turnaround — {name}"));
                }
            }
            let prompt = first_str(payload, &["prompt"]).unwrap_or("(no prompt)");
            Some(format!("Generate Image — {}", truncate_prompt(prompt, 80)))
        }
        JobType::VideoGenerate | JobType::VideoExtend | JobType::VideoBridge => {
            let prompt = first_str(payload, &["prompt"]).unwrap_or("(no prompt)");
            Some(format!("Generate Video — {}", truncate_prompt(prompt, 80)))
        }
        JobType::PersonReplace => {
            let prompt = first_str(payload, &["prompt"]).unwrap_or("(no prompt)");
            Some(format!("Person Replace — {}", truncate_prompt(prompt, 80)))
        }
        JobType::ModelDownload | JobType::ModelImport | JobType::ModelConvert => {
            let subject =
                first_str(payload, &["modelName", "filename", "modelId", "repo"]).unwrap_or("");
            if subject.is_empty() {
                Some("Model Import".to_owned())
            } else {
                Some(format!("Model Import — {subject}"))
            }
        }
        JobType::LoraImport => {
            let subject = first_str(payload, &["loraName", "filename", "loraId"]).unwrap_or("");
            if subject.is_empty() {
                Some("LoRA Import".to_owned())
            } else {
                Some(format!("LoRA Import — {subject}"))
            }
        }
        JobType::RefModImport => {
            // SW-6058: the files being imported are the subject of a download-import row.
            let count = payload
                .get("items")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let first = payload
                .get("items")
                .and_then(Value::as_array)
                .and_then(|items| items.first())
                .and_then(|item| {
                    item.get("file")
                        .or_else(|| item.get("sourceUrl"))
                        .and_then(Value::as_str)
                })
                .map(|name| name.rsplit('/').next().unwrap_or(name).to_owned())
                .unwrap_or_default();
            Some(match count {
                0 | 1 if first.is_empty() => "Import RefMod".to_owned(),
                0 | 1 => format!("Import RefMod — {first}"),
                _ => format!("Import RefMods — {first} and {} more", count - 1),
            })
        }
        JobType::LoraDownload => {
            let subject = first_str(payload, &["loraName", "loraId", "repo"]).unwrap_or("");
            if subject.is_empty() {
                Some("LoRA Download".to_owned())
            } else {
                Some(format!("LoRA Download — {subject}"))
            }
        }
        JobType::PromptRefine => {
            let prompt = first_str(payload, &["prompt"]).unwrap_or("(empty prompt)");
            Some(format!("Prompt Refine — {}", truncate_prompt(prompt, 60)))
        }
        // Person detect/track/segment + anything else — let the frontend
        // fall back to its own derivation.
        _ => None,
    }
}

/// Whether `worker` satisfies a job's `requested_gpu` routing constraint (`"auto"` matches any
/// worker; any other value requires an exact `gpu_id` match).
///
/// Shared by portable-claim worker discovery and submit-time host capacity resolution so pinned
/// jobs only inspect GPUs eligible to claim them.
pub fn worker_matches_requested_gpu(worker: &WorkerSnapshot, requested_gpu: &str) -> bool {
    requested_gpu == "auto" || requested_gpu == worker.gpu_id
}

/// Live, non-unhealthy workers on `platform` that serve `backend` (and `requested_gpu`, and the
/// job's routing facts when given): the workers whose private claim sets can authorize a portable
/// route. Reads only the snapshot columns; callers fetch the claim column for the survivors.
fn portable_claim_route_workers(
    connection: &Connection,
    backend: &str,
    platform: &str,
    requested_gpu: &str,
    worker_timeout_seconds: u64,
    facts: Option<&ClaimRoutingFacts>,
) -> JobsStoreResult<Vec<WorkerSnapshot>> {
    let cutoff = format_unix_seconds(
        now_unix_seconds().saturating_sub(worker_timeout_seconds.min(i64::MAX as u64) as i64),
    );
    let mut statement = connection.prepare(&format!(
        "select {WORKER_SNAPSHOT_COLUMNS} from workers
          where platform = ?1 and last_seen_at >= ?2 and status != 'unhealthy'"
    ))?;
    let workers = collect_workers(statement.query_map(params![platform, cutoff], row_to_worker)?)?;
    Ok(workers
        .into_iter()
        .filter(|worker| {
            let backend_matches = match backend {
                "mlx" => worker.gpu_id.eq_ignore_ascii_case("mlx"),
                "candle" => worker_is_candle(worker),
                "cpu" => worker.gpu_id.eq_ignore_ascii_case("cpu"),
                _ => false,
            };
            backend_matches
                && worker_matches_requested_gpu(worker, requested_gpu)
                && !facts.is_some_and(|facts| !worker_supports_claim_routing_facts(worker, facts))
        })
        .collect())
}

/// Offline worker rows last seen longer ago than this are deleted at startup.
///
/// Every app launch registers fresh worker incarnations and never reuses the old ids, so without
/// this the table only grows (hundreds of rows on a long-lived install), and every queue publish
/// and `GET /api/v1/workers` ships them all. Nothing holds a foreign key to `workers.id`:
/// `jobs.worker_id` on a finished job is display-only, and the web resolves a missing worker by the
/// job's `assigned_gpu` instead (`findWorkerForJob`). An offline row has no `current_job_id`, and a
/// worker that has not heartbeated for this long is long gone.
const OFFLINE_WORKER_RETENTION_DAYS: i64 = 30;

/// Startup cleanup of worker incarnations that can never run again.
///
/// Drops the private source-claim inventory of every offline row — a claim set only means something
/// for a live worker, and the paths that take a worker offline now drop it themselves — and deletes
/// offline rows older than [`OFFLINE_WORKER_RETENTION_DAYS`]. Released pages go to SQLite's
/// freelist for reuse; inside this transaction there is deliberately no VACUUM. The API compacts
/// the file afterwards only when the freelist is a large share of it
/// (`JobsStore::compact_if_fragmented` with `CompactionPolicy::STARTUP`).
/// Store `claims_json` as `worker_id`'s published claim set. Unchanged text leaves its version
/// token alone (`worker_source_claims_version_after_update`).
fn put_worker_source_claims(
    connection: &Connection,
    worker_id: &str,
    claims_json: &str,
) -> JobsStoreResult<()> {
    connection.execute(
        // An unchanged set (every heartbeat that carries claims; the sets run to megabytes) is
        // not rewritten: comparing costs a fraction of writing the row and its WAL frames.
        "insert into worker_source_claims (worker_id, claims_json) values (?1, ?2)
         on conflict(worker_id) do update set claims_json = excluded.claims_json
          where claims_json is not excluded.claims_json",
        params![worker_id, claims_json],
    )?;
    Ok(())
}

/// Whether `worker_id` holds a published claim set, without reading its text.
fn worker_has_source_claims(connection: &Connection, worker_id: &str) -> JobsStoreResult<bool> {
    Ok(connection.query_row(
        "select exists (select 1 from worker_source_claims where worker_id = ?1)",
        params![worker_id],
        |row| row.get(0),
    )?)
}

fn release_dead_worker_rows(connection: &Connection, now_unix: i64) -> JobsStoreResult<()> {
    connection.execute(
        "delete from worker_source_claims
          where worker_id in (select id from workers where status = 'offline')",
        [],
    )?;
    let cutoff = format_unix_seconds(now_unix - OFFLINE_WORKER_RETENTION_DAYS * 86_400);
    connection.execute(
        "delete from workers where status = 'offline' and last_seen_at < ?1",
        params![cutoff],
    )?;
    Ok(())
}

/// The `workers` columns [`row_to_worker`] reads — and only those. Every query that maps rows
/// through `row_to_worker` selects this list instead of `*`.
///
/// `select *` also pulls the legacy `portable_source_claims_json` column (always NULL now; the
/// inventory lives in `worker_source_claims`), which `WorkerSnapshot` never carries. With an `order by`, SQLite
/// reads and sorts every row's full record, so on a database with hundreds of worker incarnations
/// `list_workers` — run by every queue publish — took seconds where the named list takes
/// milliseconds. Callers that genuinely need the claims (route lookup, claim, replay) read that one
/// column for the specific worker they kept. `worker_queries_never_select_star` guards this.
pub(crate) const WORKER_SNAPSHOT_COLUMNS: &str = "id, gpu_id, gpu_name, status, current_job_id,      capabilities_json, loaded_models_json, utilization_json, platform, status_reason,      registered_at, last_seen_at";

fn row_to_worker(row: &Row<'_>) -> rusqlite::Result<WorkerSnapshot> {
    Ok(WorkerSnapshot {
        id: row.get("id")?,
        gpu_id: row.get("gpu_id")?,
        gpu_name: row.get("gpu_name")?,
        status: parse_string_enum(&row.get::<_, String>("status")?),
        current_job_id: row.get("current_job_id")?,
        capabilities: loads_vec(
            row.get::<_, Option<String>>("capabilities_json")?
                .as_deref(),
        ),
        loaded_models: loads_vec(
            row.get::<_, Option<String>>("loaded_models_json")?
                .as_deref(),
        ),
        utilization: loads_optional(row.get::<_, Option<String>>("utilization_json")?.as_deref()),
        platform: row.get("platform")?,
        status_reason: row.get("status_reason")?,
        registered_at: row.get("registered_at")?,
        last_seen_at: row.get("last_seen_at")?,
        extra: Default::default(),
    })
}

fn collect_jobs<F>(rows: rusqlite::MappedRows<'_, F>) -> JobsStoreResult<Vec<JobSnapshot>>
where
    F: FnMut(&Row<'_>) -> rusqlite::Result<JobSnapshot>,
{
    rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
}

fn collect_workers<F>(rows: rusqlite::MappedRows<'_, F>) -> JobsStoreResult<Vec<WorkerSnapshot>>
where
    F: FnMut(&Row<'_>) -> rusqlite::Result<WorkerSnapshot>,
{
    rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
}

fn dumps<T: serde::Serialize + ?Sized>(value: &T) -> JobsStoreResult<String> {
    // Workspace feature unification can enable serde_json/preserve_order even
    // though this crate does not request it. Sort recursively so the stored
    // bytes stay compatible with Python's sort_keys=True in either build mode.
    let mut value = serde_json::to_value(value)?;
    value.sort_all_objects();
    serde_json::to_string(&value).map_err(Into::into)
}

fn optional_dumps<T: serde::Serialize>(value: Option<&T>) -> JobsStoreResult<Option<String>> {
    value.map(dumps).transpose()
}

fn extract_ordered_artifact_ids(
    result: Option<&Map<String, Value>>,
    receipt: Option<&crate::execution_receipt::WorkerExecutionReceipt>,
) -> Option<Vec<String>> {
    if let Some(writes) = result
        .and_then(|map| map.get("assetWrites").or_else(|| map.get("datasetWrites")))
        .and_then(Value::as_array)
    {
        let ids: Vec<String> = writes
            .iter()
            .filter_map(|write| {
                write
                    .get("assetId")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .collect();
        return Some(ids);
    }
    if let Some(asset_ids) = result
        .and_then(|map| map.get("assetIds"))
        .and_then(Value::as_array)
    {
        let ids: Vec<String> = asset_ids
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        return Some(ids);
    }
    receipt.map(|receipt| {
        receipt
            .outputs
            .iter()
            .flat_map(|output| output.artifact_ids.iter().cloned())
            .collect()
    })
}

fn loads_object(value: Option<&str>) -> Map<String, Value> {
    value
        .and_then(|text| serde_json::from_str::<Map<String, Value>>(text).ok())
        .unwrap_or_default()
}

/// Recompute compact claim facts for rows written under an older projection.
/// This runs only during [`JobsStore::initialize`], never inside a claim.
fn backfill_claim_routing_facts(connection: &Connection) -> JobsStoreResult<()> {
    let pending = {
        let mut statement = connection.prepare(
            "select id, type, payload_json
               from jobs
              where claim_facts_version != ?1
                 or claim_payload_revision != payload_revision
              order by created_at asc, rowid asc",
        )?;
        let rows = statement
            .query_map(params![CLAIM_ROUTING_FACTS_VERSION], |row| {
                let id: String = row.get("id")?;
                let job_type: JobType = parse_string_enum(&row.get::<_, String>("type")?);
                let payload =
                    loads_object(row.get::<_, Option<String>>("payload_json")?.as_deref());
                Ok((id, ClaimRoutingFacts::from_parts(&job_type, &payload)))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        rows
    };
    for (id, facts) in pending {
        persist_claim_routing_facts(connection, &id, &facts)?;
    }
    Ok(())
}

fn persist_claim_routing_facts(
    connection: &Connection,
    job_id: &str,
    facts: &ClaimRoutingFacts,
) -> JobsStoreResult<()> {
    connection.execute(
        "update jobs
            set claim_facts_version = ?1,
                claim_payload_revision = payload_revision,
                claim_mlx_eligible = ?2,
                claim_candle_eligible = ?3,
                claim_candle_pose_reject = ?4,
                claim_training_mlx_only = ?5,
                claim_seedvr2_upscale = ?6,
                claim_required_capability = ?7,
                claim_real_training = ?8,
                claim_model_key_1 = ?9,
                claim_model_key_2 = ?10,
                claim_model_key_3 = ?11,
                claim_model_key_4 = ?12,
                claim_requires_nvfp4 = ?14
          where id = ?13",
        params![
            CLAIM_ROUTING_FACTS_VERSION,
            i64::from(facts.mlx_eligible),
            i64::from(facts.candle_eligible),
            i64::from(facts.candle_pose_reject),
            i64::from(facts.training_mlx_only),
            i64::from(facts.seedvr2_upscale),
            facts.required_capability.as_str(),
            i64::from(facts.real_training),
            facts.model_key(0),
            facts.model_key(1),
            facts.model_key(2),
            facts.model_key(3),
            job_id,
            i64::from(facts.requires_nvfp4),
        ],
    )?;
    Ok(())
}

/// Progress-result keys whose ABSENCE from an incoming result means "keep the
/// stored value" rather than "delete it" (the result column is replaced
/// wholesale, sc-8953 follow-through). These are the image lane's accumulated
/// fact sets — grown per finished image, streamed on the per-image / terminal
/// posts, and deliberately omitted from every per-step tick
/// (`image_jobs::slim_step_result`) so the step cadence stays O(1).
/// API-materialized `assets`/`assetIds` must survive too: a terminal full/raw post
/// commits before fallible side effects. Never erase already published assets
/// while that durable handoff is pending; successful augmentation replaces them.
const PROGRESS_RESULT_ACCUMULATION_KEYS: [&str; 5] = [
    "assetWrites",
    "generationSet",
    "prefixKvCache",
    "assets",
    "assetIds",
];

/// Merge the image lane's accumulated fact keys into an incoming progress
/// result, mirroring [`merge_training_sample_history`]: a worker result that
/// omits an accumulation key keeps the stored value instead of clearing it.
/// The worker only ever APPENDS to these (one `assetWrites` entry per finished
/// image; `generationSet` is fixed per job), so the stored value is always at
/// least as current as anything a slim tick would carry — and the full posts
/// that DO carry them land after every append, keeping the row in step.
/// The typed refusals a worker's failure records on the result (SW-7505).
const TERMINAL_REFUSAL_KEYS: [&str; 2] = ["validationRefusal", "admissionRefusal"];

/// A failure that records a typed refusal adds it to the stored result instead of replacing it:
/// the worker posts only the refusal, and every key it reported during the run stays.
fn merge_terminal_refusal(
    status: &JobStatus,
    existing_result: &Map<String, Value>,
    incoming: &mut Map<String, Value>,
) {
    if *status != JobStatus::Failed
        || !TERMINAL_REFUSAL_KEYS
            .iter()
            .any(|key| incoming.contains_key(*key))
    {
        return;
    }
    for (key, value) in existing_result {
        incoming.entry(key.clone()).or_insert_with(|| value.clone());
    }
}

fn merge_progress_result_accumulations(
    existing_result: Option<&Map<String, Value>>,
    incoming: &mut Map<String, Value>,
) {
    for key in PROGRESS_RESULT_ACCUMULATION_KEYS {
        if !incoming.contains_key(key) {
            if let Some(value) = existing_result.and_then(|result| result.get(key)) {
                incoming.insert(key.to_owned(), value.clone());
            }
        }
    }
}

/// Merge accumulated `trainingSamples` history into an incoming progress
/// result. `existing_result` is the job's current result, which
/// `update_job_progress` has already read in the same transaction — so this no
/// longer re-`select`s `result_json` per update (sc-4274 / F-CORE-14).
///
/// A training run's latest `resumeCheckpointStep` (sc-25785) and its sample
/// history also survive a result that omits them: the worker reports each only
/// when it changes, and the result column is replaced wholesale.
fn merge_training_sample_history(
    existing_result: Option<&Map<String, Value>>,
    incoming: &mut Map<String, Value>,
) {
    for key in ["resumeCheckpointStep", "trainingSamples"] {
        if !incoming.contains_key(key) {
            if let Some(value) = existing_result.and_then(|result| result.get(key)) {
                incoming.insert(key.to_owned(), value.clone());
            }
        }
    }
    let has_training_samples = incoming
        .get("trainingSamples")
        .and_then(Value::as_array)
        .is_some();
    let has_latest_training_samples = incoming
        .get("latestTrainingSamples")
        .and_then(Value::as_array)
        .is_some();
    if !has_training_samples && !has_latest_training_samples {
        return;
    }

    let mut samples = Vec::new();
    let mut seen = std::collections::HashSet::new();
    append_training_samples(
        &mut samples,
        &mut seen,
        existing_result.and_then(|result| result.get("trainingSamples")),
    );
    append_training_samples(&mut samples, &mut seen, incoming.get("trainingSamples"));
    append_training_samples(
        &mut samples,
        &mut seen,
        incoming.get("latestTrainingSamples"),
    );

    if !samples.is_empty() {
        incoming.insert("trainingSamples".to_owned(), Value::Array(samples));
    }
}

fn append_training_samples(
    samples: &mut Vec<Value>,
    seen: &mut std::collections::HashSet<String>,
    value: Option<&Value>,
) {
    let Some(array) = value.and_then(Value::as_array) else {
        return;
    };
    for sample in array {
        let key = training_sample_key(sample, samples.len());
        if seen.insert(key) {
            samples.push(sample.clone());
        }
    }
}

fn training_sample_key(sample: &Value, fallback_index: usize) -> String {
    let Some(object) = sample.as_object() else {
        return format!("sample:{fallback_index}");
    };
    for key in ["relativePath", "path", "url"] {
        if let Some(value) = object.get(key).and_then(Value::as_str) {
            if !value.is_empty() {
                return format!("{key}:{value}");
            }
        }
    }
    let step = object
        .get("step")
        .map(Value::to_string)
        .unwrap_or_else(|| "unknown".to_owned());
    let prompt = object
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or_default();
    format!("step:{step}:prompt:{prompt}:index:{fallback_index}")
}

fn loads_vec<T>(value: Option<&str>) -> Vec<T>
where
    T: DeserializeOwned,
{
    value
        .and_then(|text| serde_json::from_str::<Vec<T>>(text).ok())
        .unwrap_or_default()
}

fn encoded_worker_has_capability(encoded: &str, expected: &str) -> bool {
    loads_vec::<WorkerCapability>(Some(encoded))
        .iter()
        .any(|capability| capability.as_str() == expected)
}

fn loads_optional<T>(value: Option<&str>) -> Option<T>
where
    T: DeserializeOwned,
{
    // Best-effort worker telemetry should disappear rather than poison the queue.
    value.and_then(|text| serde_json::from_str::<T>(text).ok())
}

fn number_from_f64(value: f64) -> ContractNumber {
    Number::from_f64(value).unwrap_or_else(|| Number::from(0))
}

fn elapsed_seconds(started_at: &str, completed_at: Option<&str>) -> Option<ContractNumber> {
    let started = parse_utc_seconds(started_at)?;
    let ended = completed_at.map_or_else(|| Some(now_unix_seconds()), parse_utc_seconds)?;
    let seconds = ended.saturating_sub(started).max(0);
    Some(Number::from(seconds))
}

fn bind_fresh_long_video_workspace(payload: &mut JsonObject) -> JobsStoreResult<()> {
    use crate::project_store::{
        new_long_video_run_id, LONG_VIDEO_REVISION_KEY, LONG_VIDEO_RUN_ID_KEY,
    };
    let run_id = new_long_video_run_id()
        .map_err(|error| JobsStoreError::Io(std::io::Error::other(error.to_string())))?;
    payload.insert(LONG_VIDEO_RUN_ID_KEY.to_owned(), Value::String(run_id));
    payload.insert(LONG_VIDEO_REVISION_KEY.to_owned(), serde_json::json!(1));
    Ok(())
}

fn is_active_status(status: &str) -> bool {
    ACTIVE_STATUSES.contains(&status)
}

fn is_terminal_status(status: &str) -> bool {
    TERMINAL_STATUSES.contains(&status)
}

fn is_non_gpu_job_type(job_type: &str) -> bool {
    NON_GPU_JOB_TYPES.contains(&job_type)
}

/// The GPU routing decision for a single claim, emitted as a structured log event
/// (`gpu_route_decision`) by the API so operators can see *which backend ran a job, and
/// why* (sc-3449). Every label is named after the backend that actually claimed the job,
/// never as a deficiency: on Windows/Linux a candle (CUDA) claim is the normal happy path,
/// so the line must never read like an MLX worker is missing.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RouteDecision {
    pub job_id: String,
    pub job_type: String,
    pub model: Option<String>,
    pub requested_gpu: String,
    pub worker_id: String,
    pub gpu_id: String,
    /// `deferred_to_mlx` | `claimed_by_mlx` | `claimed_by_candle` | `claimed_by_gpu` |
    /// `explicit_gpu`.
    pub decision: &'static str,
    /// Machine-readable cause: `idle_mlx_available`, `mlx_worker`, `candle_worker`,
    /// `gpu_worker`, or `explicit_gpu`.
    pub reason: &'static str,
}

impl RouteDecision {
    fn new(
        job: &JobSnapshot,
        gpu_id: &str,
        worker_id: &str,
        decision: &'static str,
        reason: &'static str,
    ) -> Self {
        Self {
            job_id: job.id.clone(),
            job_type: job.job_type.as_str().to_owned(),
            model: job
                .payload
                .get("model")
                .and_then(Value::as_str)
                .map(str::to_owned),
            requested_gpu: job.requested_gpu.clone(),
            worker_id: worker_id.to_owned(),
            gpu_id: gpu_id.to_owned(),
            decision,
            reason,
        }
    }
}

/// Classify a *successful* claim for routing observability, named after the backend that
/// actually took the job. `None` means the claim was routing-neutral (nothing an `mlx`
/// worker would ever want, so there is nothing to explain). Every label describes what
/// happened, never a deficiency: an `mlx` worker claim is `claimed_by_mlx`, a candle
/// (Windows/Linux CUDA) claim is `claimed_by_candle`, and a user-pinned GPU is
/// `explicit_gpu`. Candle is identified by the `candle` capability marker
/// (`worker_is_candle`) — it runs on a real GPU index, so `gpu_id` alone can't distinguish
/// it. Any other GPU worker falls to the generic `claimed_by_gpu` catch-all: with the
/// Python torch worker retired from every surface, nothing else should claim these jobs, so
/// the label names no specific backend. The deferral path (a non-mlx worker yielding to an
/// idle mlx worker on Mac) is reported separately inside `claim_next_job_routed` as
/// `deferred_to_mlx`.
fn route_decision_for_claim(job: &JobSnapshot, worker: &WorkerSnapshot) -> Option<RouteDecision> {
    if !job_is_any_mlx_eligible(job) {
        return None;
    }
    let gpu_id = worker.gpu_id.as_str();
    let worker_id = worker.id.as_str();
    if gpu_id.eq_ignore_ascii_case("mlx") {
        return Some(RouteDecision::new(
            job,
            gpu_id,
            worker_id,
            "claimed_by_mlx",
            "mlx_worker",
        ));
    }
    // An explicit (non-`auto`) GPU pin is always honoured as the user asked.
    if job.requested_gpu != "auto" {
        return Some(RouteDecision::new(
            job,
            gpu_id,
            worker_id,
            "explicit_gpu",
            "explicit_gpu",
        ));
    }
    // An `auto` claim by a non-mlx GPU worker. On Windows/Linux the candle (CUDA) lane is
    // the expected home, not a fallback. The `else` is a defensive catch-all for any other
    // GPU worker — with the Python torch worker retired from every surface it should not
    // fire in practice, so it is named generically rather than after a backend that no
    // longer exists.
    if worker_is_candle(worker) {
        Some(RouteDecision::new(
            job,
            gpu_id,
            worker_id,
            "claimed_by_candle",
            "candle_worker",
        ))
    } else {
        Some(RouteDecision::new(
            job,
            gpu_id,
            worker_id,
            "claimed_by_gpu",
            "gpu_worker",
        ))
    }
}

fn should_defer_auto_gpu_claim(
    connection: &Connection,
    job: &JobSnapshot,
    worker: &WorkerSnapshot,
) -> JobsStoreResult<bool> {
    if job.requested_gpu != "auto"
        || is_non_gpu_job_type(job.job_type.as_str())
        || worker.gpu_id == "cpu"
    {
        return Ok(false);
    }
    // The in-process `mlx` worker is the designated home for the jobs it claims
    // (a non-mlx worker defers MLX-eligible jobs to it via
    // `should_defer_image_to_mlx_worker` & siblings). It must never hand one of
    // those jobs to a "healthier" non-mlx GPU through this health-based dispatch. The synthetic
    // MPS compatibility descriptor used by legacy tests represents the same physical Apple GPU
    // and would defer the job straight back, deadlocking it in the queue. Production runs the
    // supported job on the native mlx lane. Keeping mlx out of the auto-GPU health comparison
    // breaks the compatibility-path cycle regardless of utilization reporting.
    if worker.gpu_id.eq_ignore_ascii_case("mlx") {
        return Ok(false);
    }
    let current_score = dispatch_score(job, worker);
    if !current_score.has_utilization {
        return Ok(false);
    }

    let mut statement = connection.prepare(&format!(
        "
        select {WORKER_SNAPSHOT_COLUMNS} from workers
         where id != ?1
           and gpu_id != 'cpu'
           and status = 'idle'
         order by gpu_id, id
        "
    ))?;
    let candidates = collect_workers(statement.query_map(params![worker.id], row_to_worker)?)?;
    // Cache the active-GPU-job fact per gpu_id so two idle workers sharing a GPU
    // don't each re-run the same `active_gpu_job_exists` query (sc-4273).
    let mut active_by_gpu: std::collections::HashMap<String, bool> =
        std::collections::HashMap::new();
    for candidate in candidates {
        if !worker_supports_job(&candidate, job) {
            continue;
        }
        if !portable_worker_can_claim_job(connection, job, &candidate)? {
            continue;
        }
        let gpu_busy = match active_by_gpu.get(&candidate.gpu_id) {
            Some(&busy) => busy,
            None => {
                let busy = active_gpu_job_exists(connection, &candidate.gpu_id)?;
                active_by_gpu.insert(candidate.gpu_id.clone(), busy);
                busy
            }
        };
        if gpu_busy {
            continue;
        }
        let candidate_score = dispatch_score(job, &candidate);
        if dispatch_score_is_better(candidate_score, current_score) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Epic 3018 routing — prefer the in-process MLX worker for MLX-eligible image
/// jobs. A non-mlx GPU worker defers an `auto` `image_generate` job the mlx
/// worker can run when an idle `mlx` worker exists, so the fast NAX path claims
/// it. When no mlx worker is registered (Windows/Linux, or the mlx worker is
/// down), nothing defers; normal capability routing either finds another capable worker or
/// leaves the job queued. An explicit (non-`auto`) GPU choice is never soft-deferred.
fn should_defer_image_to_mlx_worker(
    connection: &Connection,
    job: &JobSnapshot,
    worker: &WorkerSnapshot,
    mlx_required: bool,
) -> JobsStoreResult<bool> {
    if worker.gpu_id.eq_ignore_ascii_case("mlx") || !job_is_mlx_eligible(job) {
        return Ok(false);
    }
    // macOS "MLX-required" (epic 3482 / sc-3483): a synthetic non-mlx descriptor NEVER claims
    // an MLX-eligible job — it yields unconditionally, even when no idle `mlx` worker is
    // ready *right now*. The job waits for the `mlx` worker and, if none takes it within
    // the grace window, `fail_stranded_mlx_jobs` fails it terminal with `mlx_unavailable`
    // rather than entering the legacy MPS compatibility branch. This covers explicit-GPU pins too:
    // production has no MPS fallback.
    if mlx_required {
        return Ok(true);
    }
    // Off (Windows/Linux/Docker, and Mac pre-cutover): defer only an `auto` job to an
    // actually-idle `mlx` worker; otherwise normal capability routing decides. An explicit
    // (non-`auto`) GPU choice is never soft-deferred.
    if job.requested_gpu != "auto" {
        return Ok(false);
    }
    idle_mlx_worker_can_claim(connection, job, worker)
}

/// Video sibling of [`should_defer_image_to_mlx_worker`] (sc-3036): a non-mlx GPU
/// worker defers an `auto` MLX-eligible `video_generate` job when an idle `mlx`
/// worker can run it. Same fallback guarantees — no mlx worker / explicit GPU →
/// never deferred.
fn should_defer_video_to_mlx_worker(
    connection: &Connection,
    job: &JobSnapshot,
    worker: &WorkerSnapshot,
    mlx_required: bool,
) -> JobsStoreResult<bool> {
    if worker.gpu_id.eq_ignore_ascii_case("mlx") || !video_job_is_mlx_eligible(job) {
        return Ok(false);
    }
    // macOS MLX-required (sc-3483): yield unconditionally, same as the image sibling.
    if mlx_required {
        return Ok(true);
    }
    if job.requested_gpu != "auto" {
        return Ok(false);
    }
    idle_mlx_worker_can_claim(connection, job, worker)
}

/// Training sibling of [`should_defer_image_to_mlx_worker`] (epic 3039): a non-mlx
/// GPU worker defers an `auto` MLX-eligible `lora_train` job when an idle `mlx`
/// worker can run it, so the native Rust trainer (`mlx_gen::load_trainer`) claims
/// it. With no mlx worker registered (Windows/Linux, or the mlx worker is down), nothing
/// defers; only a worker advertising a compatible native trainer may claim it. An explicit
/// (non-`auto`) GPU choice is never soft-deferred.
fn should_defer_training_to_mlx_worker(
    connection: &Connection,
    job: &JobSnapshot,
    worker: &WorkerSnapshot,
    mlx_required: bool,
) -> JobsStoreResult<bool> {
    if worker.gpu_id.eq_ignore_ascii_case("mlx") || !training_job_is_mlx_eligible(job) {
        return Ok(false);
    }
    // macOS MLX-required (sc-3483): yield unconditionally, same as the image sibling.
    if mlx_required {
        return Ok(true);
    }
    if job.requested_gpu != "auto" {
        return Ok(false);
    }
    idle_mlx_worker_can_claim(connection, job, worker)
}

/// Captioning sibling of [`should_defer_image_to_mlx_worker`] (sc-3556): a non-mlx
/// GPU worker defers JoyCaption dataset-caption jobs to an idle mlx worker, so the
/// native Rust captioner (`mlx_gen::load_captioner`) can run them. Without a compatible
/// native captioner, the job remains queued; explicit non-auto requests are not soft-deferred.
fn should_defer_caption_to_mlx_worker(
    connection: &Connection,
    job: &JobSnapshot,
    worker: &WorkerSnapshot,
    mlx_required: bool,
) -> JobsStoreResult<bool> {
    if worker.gpu_id.eq_ignore_ascii_case("mlx") || !caption_job_is_mlx_eligible(job) {
        return Ok(false);
    }
    if mlx_required {
        return Ok(true);
    }
    if job.requested_gpu != "auto" {
        return Ok(false);
    }
    idle_mlx_worker_can_claim(connection, job, worker)
}

/// Understanding sibling of [`should_defer_image_to_mlx_worker`] (sc-3905): a non-mlx GPU worker
/// defers an `auto` MLX-eligible SenseNova-U1 `image_vqa` / `image_interleave` job to an idle mlx
/// worker, so the in-process `T2iModel` (`vqa` / `interleave_gen`) claims it. Without a compatible
/// native understanding worker, the job remains queued; explicit non-auto requests are not soft-deferred.
fn should_defer_understanding_to_mlx_worker(
    connection: &Connection,
    job: &JobSnapshot,
    worker: &WorkerSnapshot,
    mlx_required: bool,
) -> JobsStoreResult<bool> {
    if worker.gpu_id.eq_ignore_ascii_case("mlx") || !understanding_job_is_mlx_eligible(job) {
        return Ok(false);
    }
    // macOS MLX-required (sc-3483): yield unconditionally, same as the image sibling.
    if mlx_required {
        return Ok(true);
    }
    if job.requested_gpu != "auto" {
        return Ok(false);
    }
    idle_mlx_worker_can_claim(connection, job, worker)
}

/// Whether an idle `mlx` worker (other than `worker`) exists that supports `job`
/// and has no active GPU job — the shared tail of the image/video MLX deferral.
fn idle_mlx_worker_can_claim(
    connection: &Connection,
    job: &JobSnapshot,
    worker: &WorkerSnapshot,
) -> JobsStoreResult<bool> {
    portable_mlx_worker_can_claim(connection, job, worker, true)
}

fn portable_mlx_worker_can_claim(
    connection: &Connection,
    job: &JobSnapshot,
    worker: &WorkerSnapshot,
    idle_only: bool,
) -> JobsStoreResult<bool> {
    let status_filter = if idle_only {
        "and status = 'idle'"
    } else {
        "and status in ('idle', 'busy')"
    };
    let mut statement = connection.prepare(&format!(
        "
        select {WORKER_SNAPSHOT_COLUMNS} from workers
         where id != ?1
           and gpu_id = 'mlx'
           {status_filter}
         order by id
        "
    ))?;
    let candidates = collect_workers(statement.query_map(params![worker.id], row_to_worker)?)?;
    // Every candidate here has `gpu_id = 'mlx'`, so the active-GPU-job fact is
    // identical for all of them — resolve a supporting candidate first, then run
    // `active_gpu_job_exists` once instead of once per candidate (sc-4273).
    for candidate in candidates {
        if worker_supports_job(&candidate, job)
            && portable_worker_can_claim_job(connection, job, &candidate)?
        {
            return Ok(!idle_only || !active_gpu_job_exists(connection, &candidate.gpu_id)?);
        }
    }
    Ok(false)
}

fn portable_worker_can_claim_job(
    connection: &Connection,
    job: &JobSnapshot,
    worker: &WorkerSnapshot,
) -> JobsStoreResult<bool> {
    let Some(binding) = JobsStore::read_portable_binding(connection, &job.id)? else {
        return Ok(true);
    };
    let Some(platform) = worker.platform.as_deref() else {
        return Ok(false);
    };
    let backend = if worker.gpu_id.eq_ignore_ascii_case("mlx") {
        "mlx"
    } else if worker_is_candle(worker) {
        "candle"
    } else if worker.gpu_id.eq_ignore_ascii_case("cpu") {
        "cpu"
    } else {
        return Ok(false);
    };
    let binding: crate::model_artifacts::portable_binding::PortableJobBinding =
        serde_json::from_value(binding)?;
    if !binding
        .routes
        .contains_key(&format!("{backend}:{platform}"))
    {
        return Ok(false);
    }
    let authenticated: bool = connection.query_row(
        "select source_proof_authenticated from workers where id = ?1",
        params![worker.id],
        |row| Ok(row.get::<_, i64>(0)? != 0),
    )?;
    let claims_raw: Option<String> = connection
        .query_row(
            "select claims_json from worker_source_claims where worker_id = ?1",
            params![worker.id],
            |row| row.get(0),
        )
        .optional()?;
    let claims: Vec<PortableSourceClaim> = claims_raw
        .as_deref()
        .map(serde_json::from_str)
        .transpose()?
        .unwrap_or_default();
    candidate_matches_portable_worker_sources(
        connection,
        &job.id,
        Some((backend, platform)),
        &claims,
        authenticated,
    )
}

fn active_gpu_job_exists(connection: &Connection, gpu_id: &str) -> JobsStoreResult<bool> {
    if is_apple_unified_gpu_id(gpu_id) {
        return Ok(connection
            .query_row(
                &format!(
                    "
            select id from jobs
             where lower(assigned_gpu) in ('mlx', 'mps')
               and status in ({active})
               and type not in ({})
             limit 1
            ",
                    non_gpu_job_types_sql(),
                    active = active_statuses_sql()
                ),
                [],
                |_row| Ok(()),
            )
            .optional()?
            .is_some());
    }
    Ok(connection
        .query_row(
            &format!(
                "
            select id from jobs
             where assigned_gpu = ?1
               and status in ({active})
               and type not in ({})
             limit 1
            ",
                non_gpu_job_types_sql(),
                active = active_statuses_sql()
            ),
            params![gpu_id],
            |_row| Ok(()),
        )
        .optional()?
        .is_some())
}

fn is_apple_unified_gpu_id(gpu_id: &str) -> bool {
    gpu_id.eq_ignore_ascii_case("mlx") || gpu_id.eq_ignore_ascii_case("mps")
}

impl ClaimRoutingFacts {
    fn from_job(job: &JobSnapshot) -> Self {
        let route_options =
            crate::resolved_options::RouteOptionFacts::from_payload_syntax(&job.payload);
        Self::from_job_with_route_options(job, &route_options)
    }

    fn from_job_with_route_options(
        job: &JobSnapshot,
        route_options: &crate::resolved_options::RouteOptionFacts,
    ) -> Self {
        let route_context = routing::RouteContext {
            payload: &job.payload,
            options: route_options,
        };
        let training_route = job
            .payload
            .get("plan")
            .and_then(Value::as_object)
            .filter(|_| matches!(job.job_type, JobType::LoraTrain | JobType::ControlTraining))
            .map(crate::resolved_options::TrainingRouteFacts::from_plan_syntax);
        let mlx_eligible = match job.job_type {
            JobType::ImageGenerate | JobType::ImageEdit | JobType::ImageDetail => {
                image_job_is_mlx_eligible_with_context(job, &route_context)
                    || image_detail_native_eligible(job)
            }
            JobType::VideoGenerate
            | JobType::VideoExtend
            | JobType::VideoBridge
            | JobType::PersonReplace => video_job_is_mlx_eligible(job),
            JobType::LoraTrain | JobType::ControlTraining => {
                training_job_is_mlx_eligible_with_facts(job, training_route.as_ref())
            }
            JobType::TrainingCaption => caption_job_is_mlx_eligible(job),
            JobType::ImageUpscale => upscale_job_is_mlx_eligible(job),
            JobType::VideoUpscale => video_upscale_job_is_mlx_eligible(job),
            JobType::ImageVqa | JobType::ImageInterleave => understanding_job_is_mlx_eligible(job),
            _ => true,
        };
        let candle_eligible = match job.job_type {
            JobType::ImageGenerate | JobType::ImageEdit => {
                image_job_is_candle_eligible_with_context(job, &route_context)
            }
            JobType::ImageDetail => image_detail_native_eligible(job),
            JobType::VideoGenerate
            | JobType::VideoExtend
            | JobType::VideoBridge
            | JobType::PersonReplace => {
                video_job_is_candle_eligible_with_context(job, &route_context)
            }
            JobType::LoraTrain | JobType::ControlTraining => {
                training_job_is_candle_eligible_with_facts(job, training_route.as_ref())
            }
            JobType::TrainingCaption => caption_job_is_mlx_eligible(job),
            JobType::ImageVqa | JobType::ImageInterleave => understanding_job_is_mlx_eligible(job),
            JobType::ImageUpscale => upscale_job_is_candle_eligible(job),
            JobType::VideoUpscale => video_upscale_job_is_candle_eligible(job),
            _ => true,
        };
        Self {
            job_type: job.job_type.clone(),
            mlx_eligible,
            candle_eligible,
            candle_pose_reject: image_job_candle_pose_reject_with_context(job, &route_context),
            training_mlx_only: training_kernel_is_mlx_only(job),
            seedvr2_upscale: upscale_job_requests_seedvr2(job),
            required_capability: required_capability(job).to_owned(),
            real_training: is_real_training_job(job),
            requires_nvfp4: prompt_expansion_needs_nvfp4(job),
            model_keys: desired_model_keys(&job.job_type, &job.payload),
        }
    }

    fn from_parts(job_type: &JobType, payload: &Map<String, Value>) -> Self {
        Self::from_job(&JobSnapshot {
            id: String::new(),
            job_type: job_type.clone(),
            status: JobStatus::Queued,
            project_id: None,
            project_name: None,
            payload: payload.clone(),
            result: Map::new(),
            requested_gpu: "auto".to_owned(),
            assigned_gpu: None,
            worker_id: None,
            progress: number_from_f64(0.0),
            stage: ProgressStage::Queued,
            message: String::new(),
            error: None,
            eta_seconds: None,
            elapsed_seconds: None,
            attempts: 1,
            source_job_id: None,
            duplicate_of_job_id: None,
            cancel_requested: false,
            created_at: String::new(),
            updated_at: String::new(),
            started_at: None,
            completed_at: None,
            canceled_at: None,
            last_heartbeat_at: None,
            peak_gpu_memory_pct: None,
            peak_gpu_load_pct: None,
            backend: None,
            title: None,
            memory_warning: None,
            extra: Default::default(),
        })
    }

    fn model_key(&self, index: usize) -> Option<&str> {
        self.model_keys.get(index).map(String::as_str)
    }
}

fn worker_supports_job(worker: &WorkerSnapshot, job: &JobSnapshot) -> bool {
    worker_supports_claim_routing_facts(worker, &ClaimRoutingFacts::from_job(job))
}

pub(crate) fn worker_supports_job_with_route_options(
    worker: &WorkerSnapshot,
    job: &JobSnapshot,
    route_options: &crate::resolved_options::RouteOptionFacts,
) -> bool {
    worker_supports_claim_routing_facts(
        worker,
        &ClaimRoutingFacts::from_job_with_route_options(job, route_options),
    )
}

/// The single worker-compatibility policy used by both full snapshots and the
/// persisted claim header. Keep all worker-dependent logic here; the projection
/// above only invokes the established payload predicates once per mutation.
fn worker_supports_claim_routing_facts(worker: &WorkerSnapshot, job: &ClaimRoutingFacts) -> bool {
    // sc-16260: a worker that has declared itself unhealthy — its accelerator is unusable, so
    // every job it claims is one it is certain to fail — is handed nothing at all. This is the
    // BACKSTOP, not the primary gate: the worker also withholds the capabilities it can no
    // longer serve (`with_candle_capabilities`), which is what keeps `image_generate` and
    // friends queued for a host that gets fixed. Both exist because they fail differently — the
    // capability half is what the web's queue explanation and tier pickers already read, while
    // this half holds for any future unhealthy reason whose capability set we don't yet know to
    // trim. Refuses EVERY job type, not just GPU ones: "I cannot run work" is the whole claim
    // the status makes, and the CPU utility lane is a separate worker.
    if worker.status == WorkerStatus::Unhealthy {
        return false;
    }
    if job_requires_gpu(&job.job_type) && worker.gpu_id.eq_ignore_ascii_case("cpu") {
        return false;
    }
    // Epic 3039 (sc-3049): a native-only training kernel (the retired Python MLX LTX trainer)
    // runs only on a Rust worker — a non-mlx worker must refuse it
    // (leaving it queued for the mlx worker) instead of claiming it and failing. The
    // exception (sc-8614): `krea_lora` has a candle trainer, so a
    // candle worker it is candle-eligible for must NOT be refused here (the candle training
    // gate below admits it); any non-candle, non-mlx worker still defers.
    if !worker.gpu_id.eq_ignore_ascii_case("mlx")
        && job.training_mlx_only
        && !(worker_is_candle(worker) && job.candle_eligible)
    {
        return false;
    }
    // Epic 3018/3041 + sc-3036: the in-process MLX worker (gpu_id "mlx") serves a fixed
    // set of model families. It must not claim an unsupported family or request shape; those
    // remain queued unless another capable native worker registers. Non-mlx workers are
    // unaffected here; the *preference* to route
    // eligible jobs to an idle mlx worker is a soft deferral in the claim path.
    if worker.gpu_id.eq_ignore_ascii_case("mlx") {
        // Image: sc-3026 txt2img/LoRA + sc-3060 reference/edit/inpaint/outpaint +
        // image_detail + sc-3513 the `image_edit` job type (plain Image Edit). A
        // non-MLX edit model (kolors/lens/pulid) is not MLX-eligible, so the mlx
        // worker refuses it. (z_image_edit was ported to MLX,
        // epic 3529 / sc-3923; instantid + sensenova are MLX-routed too.)
        if matches!(
            job.job_type,
            JobType::ImageGenerate | JobType::ImageEdit | JobType::ImageDetail
        ) && !job.mlx_eligible
        {
            return false;
        }
        // Video (sc-3036 + the epic-3040 cutover): the mlx worker claims MLX-eligible
        // `video_generate` jobs (Wan/LTX text_to_video / image_to_video) plus the advanced job types now ported to the Rust engine —
        // `first_last_frame` (LTX + Wan TI2V-5B, sc-3520), `extend_clip` / `video_bridge`
        // (LTX IC-LoRA, sc-3522), and `person_replace` → native Wan-VACE (sc-3521). The
        // per-(model, mode) gate in `video_job_is_mlx_eligible` keeps each mode to its
        // capable engines; everything it rejects — a non-MLX model, Wan extend/bridge
        // (no IC-LoRA keyframe-append path), LoKr-on-Wan — is refused by this worker.
        if matches!(
            job.job_type,
            JobType::VideoGenerate
                | JobType::VideoExtend
                | JobType::VideoBridge
                | JobType::PersonReplace
        ) && !job.mlx_eligible
        {
            return false;
        }
        // Training (epic 3039): the mlx worker trains only the MLX-native families
        // (z_image / sdxl / kolors / wan / ltx) via `mlx_gen::load_trainer`. `lens_lora`
        // (sidecar, no mlx-gen crate) and LoKr-on-Wan are refused by this worker.
        // Applies to both dry-run and real runs.
        if matches!(job.job_type, JobType::LoraTrain | JobType::ControlTraining)
            && !job.mlx_eligible
        {
            // ControlNet studio jobs (epic 10159) are candle-only today (no MLX control trainer — that
            // is B5/sc-10177), so `training_job_is_mlx_eligible` returns false for them and the mlx
            // worker refuses to claim, leaving the job for a candle worker.
            return false;
        }
        // Dataset captioning has separate provider capabilities for JoyCaption and Loop-9B.
        if matches!(job.job_type, JobType::TrainingCaption) && !job.mlx_eligible {
            return false;
        }
        // Image upscale (sc-3489): the mlx worker runs Real-ESRGAN (the default engine) via
        // `ort`/CoreML and SeedVR2 via in-process `mlx-gen-seedvr2` (sc-4815). Any other
        // engine has no Rust path, so the mlx worker refuses it and it remains queued.
        if matches!(job.job_type, JobType::ImageUpscale) && !job.mlx_eligible {
            return false;
        }
        // Video upscale (epic 4811 / sc-4816): the MLX worker runs the native SeedVR2 engine
        // (`mlx-gen-seedvr2`). Any non-SeedVR2 engine is refused; Candle owns the same SeedVR2-only
        // contract off-Mac.
        if matches!(job.job_type, JobType::VideoUpscale) && !job.mlx_eligible {
            return false;
        }
        // SenseNova-U1 understanding (sc-3905): the mlx worker serves `image_vqa` /
        // `image_interleave` only for the SenseNova-U1 ids (the sole in-process understanding
        // path). A non-SenseNova understanding job is not MLX-eligible, so the mlx worker
        // refuses it and it remains queued.
        if matches!(job.job_type, JobType::ImageVqa | JobType::ImageInterleave) && !job.mlx_eligible
        {
            return false;
        }
    }
    // No-silent-T2I / no-fallback (sc-5968, epic 5483): any non-candle, non-mlx GPU descriptor must
    // DECLINE the unsupported-pose shapes the candle worker owns-to-reject (an `advanced.poses` job
    // on a candle model with no pose lane), so no generic claimant can silently render an
    // unconditioned T2I image and the candle worker reliably wins
    // them (then rejects with a typed error). Mac is unaffected: those shapes are MLX-served there
    // (model_mac_support pose), so the `mlx` worker still claims them and other descriptors decline.
    if !worker_is_candle(worker)
        && !worker.gpu_id.eq_ignore_ascii_case("mlx")
        && job.candle_pose_reject
    {
        return false;
    }
    // Candle (Windows/CUDA) lane (epic 3672 image sc-3678; epic 5095 image families sc-5096 + video
    // sc-5097): the candle worker advertises broad image/video job capabilities, then the route
    // predicates narrow them to concrete per-family base, conditioned, adapter, and control lanes.
    // It must refuse every model/request-shape/tier/adapter combination those predicates do not own,
    // so unsupported work remains queued unless another capable native worker registers. Identified
    // by the `candle` marker capability (not `gpu_id`, which is a real CUDA index here). When candle
    // is disabled the marker is absent and this is inert.
    if worker_is_candle(worker) {
        // ImageGenerate + ImageEdit: claim the candle-served shapes (incl. the sc-5487
        // SdxlEdit/Flux2Edit/QwenEdit `image_edit` lanes) AND the unsupported-pose shapes the candle
        // worker must OWN to reject (an `advanced.poses` job on a candle model with no pose lane) — so
        // those fail loudly on candle instead of silently rendering an unconditioned T2I
        // image (sc-5968, the no-fallback / no-silent-T2I directive). Every other unsupported shape is
        // declined and remains queued. `image_edit` is gated
        // here too (mirroring the mlx `JobType::ImageGenerate | JobType::ImageEdit` claim arm): without
        // it an unsupported edit model would be claimed by candle and fail instead of remaining queued.
        if matches!(job.job_type, JobType::ImageGenerate | JobType::ImageEdit)
            && !(job.candle_eligible || job.candle_pose_reject)
        {
            return false;
        }
        if matches!(job.job_type, JobType::ImageDetail) && !job.candle_eligible {
            return false;
        }
        // The candle worker advertises only the base `video_generate` (txt2video); refuse the
        // advanced video job types and every non-eligible `video_generate` shape.
        if matches!(
            job.job_type,
            JobType::VideoGenerate
                | JobType::VideoExtend
                | JobType::VideoBridge
                | JobType::PersonReplace
        ) && !job.candle_eligible
        {
            return false;
        }
        // Training (sc-7817 / sc-13870): the candle worker trains only candle-native families
        // (sdxl / z_image / lens / Krea / LTX / the Wan A14B T2V MoE) via
        // `gen_core::load_trainer`. Everything else — Kolors, the dense Wan 5B, Wan I2V A14B — remains
        // queued. WITHOUT this gate the candle worker would claim a real
        // training job it can't execute (the `lora_train_execute` advertisement is coarse — it lights
        // up whenever ANY candle trainer is registered) and fail it terminally instead of leaving it
        // queued. Applies to both dry-run and real runs; mirrors the mlx training gate above.
        if matches!(job.job_type, JobType::LoraTrain | JobType::ControlTraining)
            && !job.candle_eligible
        {
            // Same gate for the ControlNet studio job (epic 10159): the candle worker claims it only
            // when its resolved plan's kernel (`krea_control`) has a candle trainer registered;
            // otherwise it stays queued (never mis-claimed and failed terminally).
            return false;
        }
        // Both backends share the captioner request shape. The portable binding restricts
        // a Loop job to platforms with the exact tier, and the capability check selects the provider.
        if matches!(job.job_type, JobType::TrainingCaption) && !job.candle_eligible {
            return false;
        }
        // SenseNova-U1 understanding (sc-5501): the candle worker serves `image_vqa` /
        // `image_interleave` only for the SenseNova-U1 ids (via the concrete candle `T2iModel::{vqa,
        // interleave_gen}` — the off-Mac sibling of the MLX understanding path). Eligibility is
        // backend-neutral (the model is SenseNova-U1), so reuse the understanding gate; a
        // non-SenseNova understanding job is refused and remains queued.
        if matches!(job.job_type, JobType::ImageVqa | JobType::ImageInterleave)
            && !job.candle_eligible
        {
            return false;
        }
        // Image upscale (sc-5928 SeedVR2 + sc-5499 Real-ESRGAN, epic 4811 / epic 5482): the candle
        // worker serves Real-ESRGAN (`ort`/CUDA, sc-5499) AND SeedVR2 (`candle-gen-seedvr2`, the
        // Windows/CUDA sibling of mlx-gen-seedvr2). Any other engine has no candle path, so
        // it is refused and remains queued.
        if matches!(job.job_type, JobType::ImageUpscale) && !job.candle_eligible {
            return false;
        }
        // Video upscale (sc-5928): the candle worker serves the net-new SeedVR2 video upscaler. A
        // non-SeedVR2 engine is refused (no other video-upscale backend exists off-Mac).
        if matches!(job.job_type, JobType::VideoUpscale) && !job.candle_eligible {
            return false;
        }
    }
    // SeedVR2 upscaling runs on the native MLX worker (Mac) or the candle worker (Windows/Linux).
    // Any generic GPU/CPU descriptor (neither `mlx` nor candle) must refuse a
    // SeedVR2 `image_upscale` job so it stays queued for the mlx/candle worker instead of being
    // claimed and failing with "no generator registered". `video_upscale` is candle/mlx-only by
    // capability, so it needs no extra generic-worker guard here.
    if !worker.gpu_id.eq_ignore_ascii_case("mlx")
        && !worker_is_candle(worker)
        && job.seedvr2_upscale
    {
        return false;
    }
    let advertises = |capability: &str| {
        worker
            .capabilities
            .iter()
            .any(|owned| owned.as_str() == capability)
    };
    if !advertises(&job.required_capability) {
        return false;
    }
    // A real (non-dry-run) LoRA training job additionally needs the execute
    // capability, which a worker advertises only when its inference backend is
    // available. Dry-run plan validation needs just the base `lora_train`
    // capability. This keeps a real run queued for a capable worker instead of
    // failing terminally after a worker without a matching native engine claims it.
    // SW-7102: an NVFP4-frozen MiniMax-H3-Image expansion runs only on a Blackwell CUDA worker,
    // in addition to the `prompt_refine` provider checked above.
    if job.requires_nvfp4 && !advertises(crate::contracts::NVFP4_WORKER_CAPABILITY) {
        return false;
    }
    if job.real_training {
        return advertises(WorkerCapability::LoraTrainExecute.as_str());
    }
    true
}

/// True when a job is a real (non-dry-run) training run — it needs the execute capability
/// ([`WorkerCapability::LoraTrainExecute`]), not just the base plan-validation capability. A
/// `lora_train` payload defaults to dry-run so only an explicit `dryRun: false` counts; a
/// `control_training` studio job (epic 10159) has no dry-run mode — it always renders + trains — so it
/// is always a real run.
fn is_real_training_job(job: &JobSnapshot) -> bool {
    match job.job_type {
        JobType::ControlTraining => true,
        JobType::LoraTrain => job.payload.get("dryRun").and_then(Value::as_bool) == Some(false),
        _ => false,
    }
}

/// The worker capability a job requires. Person detection/tracking default to
/// the real, model-backed capability served by a native GPU worker; an
/// explicit `preview: true` payload requests the Rust utility worker's
/// procedural preview capability instead — so a real job never routes to the
/// placeholder. Mirrors the dry-run training capability split.
fn required_capability(job: &JobSnapshot) -> &str {
    match job.job_type {
        JobType::TimelineExport if crate::h3_sequence::is_linked_sequence_export(job) => {
            WorkerCapability::LinkedSequenceExport.as_str()
        }
        JobType::VideoGenerate
        | JobType::VideoExtend
        | JobType::VideoBridge
        | JobType::PersonReplace
            if sceneworks_options::h3_continuity::h3_continuity_authored(&job.payload) =>
        {
            WorkerCapability::H3Continuity.as_str()
        }
        JobType::VideoGenerate
            if sceneworks_options::video_windows::video_windows_authored(&job.payload) =>
        {
            match job.payload.get("model").and_then(Value::as_str) {
                Some("ltx_2_3") => WorkerCapability::LtxVideoWindows.as_str(),
                _ => WorkerCapability::VideoWindows.as_str(),
            }
        }
        JobType::VideoGenerate | JobType::VideoExtend | JobType::VideoBridge
            if sceneworks_options::ltx_continuity::ltx_continuity_authored(&job.payload) =>
        {
            WorkerCapability::LtxContinuity.as_str()
        }
        JobType::VectorGenerate => match job.payload.get("mode").and_then(Value::as_str) {
            Some("image_to_svg") => WorkerCapability::VectorImageToSvg.as_str(),
            Some("text_to_svg") => WorkerCapability::VectorTextToSvg.as_str(),
            _ => JobType::VectorGenerate.as_str(),
        },
        JobType::PersonDetect if person_job_is_preview(job) => {
            WorkerCapability::PersonDetectPreview.as_str()
        }
        JobType::PersonTrack if person_job_is_preview(job) => {
            WorkerCapability::PersonTrackPreview.as_str()
        }
        // The ControlNet studio job (epic 10159) trains through the same executor as `lora_train` and
        // is served by any worker that advertises the training capability — it has no dedicated
        // capability of its own (the real-run gate below additionally requires `lora_train_execute`).
        JobType::ControlTraining => WorkerCapability::LoraTrain.as_str(),
        // Dataset subject masks (sc-2126) run the same SAM3 checkpoint as smart-select, so they route
        // to any worker advertising `image_segment` instead of a capability of their own.
        JobType::DatasetSubjectMask => WorkerCapability::ImageSegment.as_str(),
        // SW-7083: a JoyCaption describe job runs the JoyCaption captioner that serves
        // `training_caption`, so it needs a worker that links that captioner.
        JobType::DatasetBatchDescribe
            if crate::dataset_batch_describe::payload_uses_joycaption(&job.payload) =>
        {
            WorkerCapability::TrainingCaption.as_str()
        }
        // SW-7082: the dataset batch describer runs the Vision Captioner on the native
        // `core_llm::TextLlm` provider that serves `prompt_refine`, so it routes by that capability.
        JobType::DatasetBatchDescribe => WorkerCapability::PromptRefine.as_str(),
        // SW-6061: a RefMod batch runs the `ref_mod_create` extraction once per dataset, so it routes
        // to any worker advertising that capability.
        JobType::RefModBatchCreate => WorkerCapability::RefModCreate.as_str(),
        JobType::TrainingCaption
            if job.payload.get("captioner").and_then(Value::as_str)
                == Some(crate::loop_utility::CAPTIONER)
                && job.payload.get("mode").and_then(Value::as_str) != Some("triggerOnly") =>
        {
            WorkerCapability::PromptRefine.as_str()
        }
        // A download that ends in a LOCAL DERIVATION (sc-22999: YuE2's q8 / q4 tiers) runs the
        // audio lane's snapshot preparer after the fetch, so only a worker that links the audio lane
        // may claim it. `audio_generate` is advertised exactly when that lane is linked
        // (`inference_runtime::audio()`); the utility worker of a server build without the lane
        // (the Docker image) therefore leaves it queued for the GPU worker instead of failing it.
        // A FLUX 3 local derivation (sc-26241: the q4/q8 native packages) runs the image lane's
        // own converter, so only an image worker may claim it.
        JobType::ModelDownload
            if job
                .payload
                .get("localDerivation")
                .and_then(|block| block.get("conversion"))
                .and_then(Value::as_str)
                .is_some_and(|conversion| {
                    conversion.starts_with(FLUX3_CONVERSION_PREFIX)
                        || crate::image_request::ideogram46_affine_conversion(conversion).is_some()
                }) =>
        {
            WorkerCapability::ImageGenerate.as_str()
        }
        JobType::ModelDownload if job.payload.contains_key("localDerivation") => {
            WorkerCapability::AudioGenerate.as_str()
        }
        // A tier with a CUDA device floor (sc-26241: the FLUX 3 FP8R / NVFP4 publisher packages;
        // SW-6135: Krea 2 Turbo W4A8) runs only past it. The worker advertises the floor's marker
        // exactly when its GPU clears it, so the job stays queued for a capable worker instead of
        // being claimed and refused at load.
        JobType::ImageGenerate | JobType::ImageEdit => {
            tier_required_worker_capability(job).unwrap_or_else(|| job.job_type.as_str())
        }
        _ => job.job_type.as_str(),
    }
}

/// Whether a prompt-refine job is a MiniMax-H3-Image expansion frozen to the NVFP4 tier. Such a job
/// still requires `prompt_refine` (the linked text provider) and ALSO the NVFP4 device marker:
/// the marker is advertised from GPU compute capability alone, so neither implies the other.
pub(crate) fn prompt_expansion_needs_nvfp4(job: &JobSnapshot) -> bool {
    job.payload.get("task").and_then(Value::as_str)
        == Some(crate::contracts::MINIMAX_H3_IMAGE_EXPAND_TASK)
        && job
            .payload
            .get(crate::contracts::MINIMAX_H3_IMAGE_PE_TIER_KEY)
            .and_then(Value::as_str)
            .is_some_and(|tier| tier.trim().eq_ignore_ascii_case("nvfp4"))
}

/// The `localDerivation.conversion` prefix of every FLUX 3 native conversion (sc-26241).
pub const FLUX3_CONVERSION_PREFIX: &str = "flux3-";

/// The device-floor marker an image job's admitted tier requires, if any: one entry per tier
/// whose loader refuses a device below its floor rather than falling back.
///
/// * FLUX 3 FP8R / NVFP4 publisher packages (sc-26241): `fp8r` / `flux3_nvfp4`.
/// * Krea 2 Turbo W4A8 (SW-6135): `w4a8` (sm_80), read off the admitted tier, so a top-level
///   `variant` and `advanced.quantTier` select it alike.
///
/// The legacy standard-tier `nvfp4` label needs no entry: a host below sm_120 deliberately resolves
/// another installed tier and records that tier (sc-11042), and the MiniMax-H3-Image prompt
/// expander's NVFP4 package is gated by [`prompt_expansion_needs_nvfp4`].
fn tier_required_worker_capability(job: &JobSnapshot) -> Option<&'static str> {
    let model = job.payload.get("model").and_then(Value::as_str)?;
    if crate::image_request::FLUX3_TIERED_MODEL_IDS.contains(&model) {
        return routing::mlx::flux3_payload_tier(&job.payload)
            .ok()?
            .required_worker_capability();
    }
    let admitted =
        crate::model_artifacts::artifact_selection::requested_runtime_variant(&job.payload);
    if model == crate::image_request::ideogram46::ID {
        return crate::image_request::ideogram46::CANDLE_FORMATS
            .iter()
            .find_map(|&(tier, marker, _)| (Some(tier) == admitted.as_deref()).then_some(marker));
    }
    if model == crate::image_request::W4A8_TIER_MODEL_ID
        && admitted
            .as_deref()
            .is_some_and(crate::image_request::is_w4a8_tier)
    {
        return Some(crate::image_request::W4A8_QUANT_TIER);
    }
    None
}

/// True when a person detection/tracking job explicitly opts into the procedural
/// preview path (`preview: true`); real model-backed runs are the default.
fn person_job_is_preview(job: &JobSnapshot) -> bool {
    matches!(job.job_type, JobType::PersonDetect | JobType::PersonTrack)
        && job.payload.get("preview").and_then(Value::as_bool) == Some(true)
}

#[derive(Debug, Clone, Copy)]
struct DispatchScore {
    has_utilization: bool,
    free_memory_mb: f64,
    memory_usage_percent: f64,
    gpu_load_percent: f64,
    warm_model: bool,
    /// The worker holds the exact model and tier this job loads: an LLM or an image/video generator.
    warm_resident: bool,
}

fn dispatch_score(job: &JobSnapshot, worker: &WorkerSnapshot) -> DispatchScore {
    let utilization = worker.utilization.as_ref();
    let total = utilization.and_then(|item| item.memory_total_mb);
    let used = utilization.and_then(|item| item.memory_used_mb);
    let gpu_load = utilization.and_then(|item| item.gpu_load_percent);
    // Derive free memory only from data the worker actually reported: an explicit
    // free reading, or total-minus-used when both are present. A worker that
    // reports no utilization at all must stay `has_utilization = false` so the
    // auto-GPU dispatcher leaves it alone — the earlier `total.checked_sub(used)`
    // with total/used defaulted to 0 yielded `Some(0)`, which scored a
    // no-utilization worker as a real GPU with 0 MB free. That made the
    // Apple-Silicon `mlx` worker (whose nvidia-smi probe finds nothing, so it
    // never reports utilization) always look "worse" than the idle Python `mps`
    // worker, so it deferred every MLX-eligible job to `mps` — which deferred the
    // same job right back to `mlx` (`should_defer_image_to_mlx_worker`), leaving
    // it queued on "Waiting for an available worker" forever (sc-3289 regression).
    let free = utilization
        .and_then(|item| item.memory_free_mb)
        .or_else(|| match (total, used) {
            (Some(total), Some(used)) => total.checked_sub(used),
            _ => None,
        });
    let memory_usage_percent = match (total, used) {
        (Some(total), Some(used)) if total > 0 => used as f64 / total as f64 * 100.0,
        _ => 0.0,
    };
    let warm_model = job_matches_loaded_model(job, worker);
    DispatchScore {
        has_utilization: free.is_some() || gpu_load.is_some() || total.is_some(),
        free_memory_mb: free.unwrap_or(0) as f64,
        memory_usage_percent,
        gpu_load_percent: gpu_load.unwrap_or(0.0),
        warm_model,
        warm_resident: (warm_model
            && !llm_model_affinity_keys(&job.job_type, &job.payload).is_empty())
            || job_matches_resident_generator(job, worker),
    }
}

fn dispatch_score_is_better(candidate: DispatchScore, current: DispatchScore) -> bool {
    if !candidate.has_utilization || !current.has_utilization {
        return false;
    }

    // A resident model accounts for most of its GPU's used memory. Comparing free VRAM first
    // would send the next request to an empty GPU and load another copy. Preserve healthy warm
    // residency ahead of memory relief; still allow another worker when that GPU is under load.
    let candidate_warm = candidate.warm_resident
        && candidate.gpu_load_percent < DISPATCH_HIGH_LOAD_THRESHOLD_PERCENT;
    let current_warm =
        current.warm_resident && current.gpu_load_percent < DISPATCH_HIGH_LOAD_THRESHOLD_PERCENT;
    if candidate_warm != current_warm {
        return candidate_warm;
    }

    let free_delta = candidate.free_memory_mb - current.free_memory_mb;
    let load_delta = current.gpu_load_percent - candidate.gpu_load_percent;
    let usage_delta = current.memory_usage_percent - candidate.memory_usage_percent;
    // Prefer a meaningfully freer/lower-load GPU, with tolerance bands so two
    // similarly healthy GPUs do not trade claims back and forth on tiny deltas.
    let candidate_is_not_worse = candidate.free_memory_mb + DISPATCH_MEMORY_NOT_WORSE_TOLERANCE_MB
        >= current.free_memory_mb
        && candidate.gpu_load_percent
            <= current.gpu_load_percent + DISPATCH_LOAD_NOT_WORSE_TOLERANCE_PERCENT
        && candidate.memory_usage_percent
            <= current.memory_usage_percent + DISPATCH_MEMORY_USAGE_NOT_WORSE_TOLERANCE_PERCENT;
    let candidate_relief = free_delta >= DISPATCH_MEMORY_RELIEF_THRESHOLD_MB
        || load_delta >= DISPATCH_LOAD_RELIEF_THRESHOLD_PERCENT
        || usage_delta >= DISPATCH_MEMORY_USAGE_RELIEF_THRESHOLD_PERCENT;

    if candidate_is_not_worse && candidate_relief {
        return true;
    }
    if candidate_is_not_worse && candidate.warm_model && !current.warm_model {
        return true;
    }
    (current.free_memory_mb < DISPATCH_LOW_MEMORY_THRESHOLD_MB
        && candidate.free_memory_mb >= DISPATCH_HEALTHY_MEMORY_THRESHOLD_MB)
        || (current.gpu_load_percent >= DISPATCH_HIGH_LOAD_THRESHOLD_PERCENT
            && candidate.gpu_load_percent <= DISPATCH_RECOVERED_LOAD_THRESHOLD_PERCENT)
        || (current.memory_usage_percent >= DISPATCH_HIGH_MEMORY_USAGE_THRESHOLD_PERCENT
            && candidate.memory_usage_percent <= DISPATCH_RECOVERED_MEMORY_USAGE_THRESHOLD_PERCENT)
}

/// Header-only compatibility for claim selection. The persisted facts were
/// produced by the same payload predicates as [`worker_supports_job`], and the
/// worker-dependent policy itself is shared verbatim.
fn worker_may_support_claim_candidate(worker: &WorkerSnapshot, candidate: &ClaimCandidate) -> bool {
    worker_supports_claim_routing_facts(worker, &candidate.facts)
}

/// Scan durable candidate headers, select the exact compatibility/affinity
/// winner entirely from scalars, then hydrate that one routing snapshot.
#[allow(clippy::too_many_arguments)] // claim selection threads every durable routing fact
fn choose_claimable_job_from_candidates(
    connection: &Connection,
    candidates: Vec<ClaimCandidate>,
    worker: &WorkerSnapshot,
    hydration: &mut ClaimHydrationStats,
    portable_route: Option<(&str, &str)>,
    worker_claims: &[PortableSourceClaim],
    authenticated_for_dynamic_source: bool,
) -> JobsStoreResult<Option<JobSnapshot>> {
    let mut compatible = Vec::new();
    let mut highest_compatible_rank = None;

    for candidate in candidates {
        hydration.candidate_rows_scanned += 1;
        if highest_compatible_rank.is_some_and(|rank| candidate.queue_rank < rank) {
            break;
        }
        if !worker_may_support_claim_candidate(worker, &candidate) {
            continue;
        }
        if !candidate_matches_portable_worker_sources(
            connection,
            &candidate.id,
            portable_route,
            worker_claims,
            authenticated_for_dynamic_source,
        )? {
            continue;
        }
        highest_compatible_rank.get_or_insert(candidate.queue_rank);
        compatible.push(candidate);
    }

    let Some(selected) = choose_claimable_candidate(compatible, worker) else {
        return Ok(None);
    };
    let job = connection.query_row(
        "select * from jobs where id = ?1 and status = 'queued'",
        params![selected.id],
        row_to_job,
    )?;
    hydration.routing_snapshots_hydrated += 1;
    if selected.facts != ClaimRoutingFacts::from_job(&job) {
        return Err(JobsStoreError::ClaimRoutingFactsMismatch {
            job_id: job.id,
            version: CLAIM_ROUTING_FACTS_VERSION,
        });
    }
    Ok(Some(job))
}

fn candidate_matches_portable_worker_sources(
    connection: &Connection,
    job_id: &str,
    portable_route: Option<(&str, &str)>,
    worker_claims: &[PortableSourceClaim],
    authenticated_for_dynamic_source: bool,
) -> JobsStoreResult<bool> {
    let Some(binding) = JobsStore::read_portable_binding(connection, job_id)? else {
        // A pre-registry model job has no authenticated source closure. It must be upgraded
        // before any worker can fetch or load it, whatever claim protocol version the worker
        // speaks (an omitted version is not a weaker policy). Model-free operational jobs keep
        // their existing claim protocol.
        let (raw_type, raw_payload): (String, Option<String>) = connection.query_row(
            "select type, payload_json from jobs where id = ?1",
            params![job_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        let job_type: JobType = parse_string_enum(&raw_type);
        let payload = loads_object(raw_payload.as_deref());
        return Ok(crate::model_artifacts::portable_binding::model_free_job(
            &job_type, &payload,
        ));
    };
    let Some((backend, platform)) = portable_route else {
        return Ok(false);
    };
    let binding: crate::model_artifacts::portable_binding::PortableJobBinding =
        serde_json::from_value(binding)?;
    let route = binding
        .select_route(backend, platform)
        .map_err(|error| JobsStoreError::InvalidStatus(error.to_string()))?;
    let has_digest = route
        .models
        .iter()
        .flat_map(|model| &model.members)
        .any(|member| {
            matches!(
                member.source,
                crate::model_artifacts::portable_binding::PortableSourceIdentity::Digest { .. }
            )
        });
    let (job_type, payload) = if has_digest {
        let (raw_type, raw): (String, String) = connection.query_row(
            "select type, payload_json from jobs where id = ?1",
            params![job_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        (
            parse_string_enum::<JobType>(&raw_type),
            serde_json::from_str(&raw)?,
        )
    } else {
        (JobType::Placeholder, Value::Null)
    };
    let dynamic_utility_primary = matches!(
        job_type,
        JobType::DatasetAnalysis | JobType::TrainingCaption
    ) && route.models.iter().any(|model| {
        model.slot == "modelManifestEntries/0" && model.members.iter().any(|member| {
            member.role == crate::model_artifacts::ArtifactMemberRole::Primary
                && matches!(
                    member.source,
                    crate::model_artifacts::portable_binding::PortableSourceIdentity::Digest { .. }
                )
        })
    });
    if dynamic_utility_primary && !authenticated_for_dynamic_source {
        return Ok(false);
    }
    Ok(route.models.iter().all(|model| {
        model.members.iter().all(|member| {
            use crate::model_artifacts::portable_binding::{
                portable_closure_sha256, registered_digest_member_claim_id, PortableSourceIdentity,
                PortableSourceProvenance,
            };
            match &member.source {
                PortableSourceIdentity::Revision { .. } => true,
                PortableSourceIdentity::WorkerClaim { .. } => worker_claims
                    .iter()
                    .any(|claim| claim.matches_worker_claim_member(member).is_ok()),
                PortableSourceIdentity::Digest { sha256 } => {
                    let Ok(source_id) = registered_digest_member_claim_id(model, member, &payload)
                    else {
                        return false;
                    };
                    worker_claims.iter().any(|claim| {
                        claim.source_id == source_id
                            && claim.provenance == PortableSourceProvenance::OperatorOverride
                            && claim.files == member.files
                            && portable_closure_sha256(&claim.files).ok().as_deref()
                                == Some(sha256.as_str())
                    })
                }
            }
        })
    }))
}

fn choose_claimable_candidate(
    compatible: Vec<ClaimCandidate>,
    worker: &WorkerSnapshot,
) -> Option<ClaimCandidate> {
    let first = compatible.first()?;
    // Compatibility scanning already stopped below the first compatible rank.
    // Preserve the pre-existing affinity order inside that rank: oldest
    // explicit-GPU match, then oldest warm-model auto job, then FIFO.
    if is_non_gpu_job_type(first.job_type.as_str()) || first.requested_gpu != "auto" {
        return compatible.into_iter().next();
    }
    if let Some(explicit_gpu_job) = compatible
        .iter()
        .find(|job| !is_non_gpu_job_type(job.job_type.as_str()) && job.requested_gpu != "auto")
        .cloned()
    {
        return Some(explicit_gpu_job);
    }
    compatible
        .iter()
        .find(|candidate| candidate_matches_loaded_model(candidate, worker))
        .cloned()
        .or_else(|| compatible.into_iter().next())
}

fn candidate_matches_loaded_model(candidate: &ClaimCandidate, worker: &WorkerSnapshot) -> bool {
    candidate.requested_gpu == "auto"
        && !is_non_gpu_job_type(candidate.job_type.as_str())
        && routing_model_keys_match_loaded(&candidate.facts.model_keys, worker)
}

fn job_matches_loaded_model(job: &JobSnapshot, worker: &WorkerSnapshot) -> bool {
    if job.requested_gpu != "auto"
        || is_non_gpu_job_type(job.job_type.as_str())
        || worker.loaded_models.is_empty()
    {
        return false;
    }
    routing_model_keys_match_loaded(&desired_model_keys(&job.job_type, &job.payload), worker)
}

/// Whether an idle GPU already holds the image/video generator an auto-GPU job will load.
fn job_matches_resident_generator(job: &JobSnapshot, worker: &WorkerSnapshot) -> bool {
    job.requested_gpu == "auto"
        && generator_affinity_key(&job.job_type, &job.payload)
            .is_some_and(|key| worker.loaded_models.contains(&key))
}

fn routing_model_keys_match_loaded(keys: &[String], worker: &WorkerSnapshot) -> bool {
    if worker.loaded_models.is_empty() {
        return false;
    }
    worker
        .loaded_models
        .iter()
        .any(|loaded_model| keys.iter().any(|key| key == loaded_model))
}

/// Scheduling hints for LLM jobs, shared by persisted claim headers and native cache heartbeats.
/// These never bypass the cache's exact load-key/source validation or request memory admission.
pub fn llm_model_affinity_keys(job_type: &JobType, payload: &Map<String, Value>) -> Vec<String> {
    if !matches!(
        job_type,
        JobType::PromptRefine
            | JobType::DatasetBatchDescribe
            | JobType::TrainingCaption
            | JobType::ImageVqa
            | JobType::ImageInterleave
            | JobType::VectorGenerate
            | JobType::CatalogAnalysis
    ) || crate::model_artifacts::portable_binding::model_free_job(job_type, payload)
    {
        return Vec::new();
    }
    let Some(model) = payload.get("model").and_then(Value::as_str).map(str::trim) else {
        return Vec::new();
    };
    if model.is_empty() {
        return Vec::new();
    }
    let variant = match payload.get("variant") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => Some(value.trim()),
        _ => return Vec::new(),
    };
    let describer = crate::dataset_batch_describe::tiered_describer(Some(model))
        .or_else(|| crate::dataset_batch_describe::tiered_describer_by_id(model));
    let (model, tier) = if let Some(describer) = describer {
        let Ok(tier) = describer.resolve_tier(variant) else {
            return Vec::new();
        };
        (describer.model_id, tier)
    } else if model == crate::loop_utility::MODEL_REPO {
        let Ok(tier) = crate::loop_utility::tier(variant) else {
            return Vec::new();
        };
        (model, tier)
    } else {
        (model, variant.unwrap_or_default())
    };
    // A model selector may be a local path. Keep heartbeat metadata bounded and avoid publishing
    // that path through the public worker inventory; matching needs only a stable equality key.
    let identity = serde_json::json!([model, tier]).to_string();
    vec![format!(
        "llm:{}",
        crate::hashing::sha256_bytes(identity.as_bytes())
    )]
}

/// Scheduling hint for image/video generation, shared by auto-GPU dispatch and the generator
/// cache's heartbeat: the catalog model and the tier the request names, e.g. `minimax_h3_image:q8`.
/// LoRAs, prompts and sizes are left out because they do not decide which base weights are loaded.
/// Like the LLM keys, it never bypasses the cache's load identity or request memory admission, and
/// it is not a claim header key: it picks between idle GPUs and does not reorder the queue.
pub fn generator_affinity_key(job_type: &JobType, payload: &Map<String, Value>) -> Option<String> {
    if !matches!(
        job_type,
        JobType::ImageGenerate
            | JobType::ImageEdit
            | JobType::VideoGenerate
            | JobType::VideoExtend
            | JobType::VideoBridge
            | JobType::PersonReplace
    ) {
        return None;
    }
    let model = payload.get("model").and_then(Value::as_str)?.trim();
    // The public worker inventory shows this key, so only a catalog id is published, never a path.
    if model.is_empty() || model.contains(['/', '\\', ':']) {
        return None;
    }
    let tier = crate::model_artifacts::artifact_selection::requested_runtime_variant(payload);
    Some(format!("{model}:{}", tier.as_deref().unwrap_or("default")))
}

fn desired_model_keys(job_type: &JobType, payload: &Map<String, Value>) -> Vec<String> {
    let llm_keys = llm_model_affinity_keys(job_type, payload);
    if !llm_keys.is_empty() {
        return llm_keys;
    }
    let mut keys = Vec::new();
    push_string_value(&mut keys, payload.get("model"));
    push_string_value(&mut keys, payload.get("repo"));
    let options = crate::resolved_options::RouteOptionFacts::from_payload_syntax(payload);
    for field in [&options.model_repo, &options.repo] {
        if let crate::resolved_options::RouteField::Valid(value) = field {
            if !value.is_empty() {
                keys.push(value.clone());
            }
        }
    }
    keys.sort();
    keys.dedup();
    keys
}

fn push_string_value(output: &mut Vec<String>, value: Option<&Value>) {
    if let Some(value) = value
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        output.push(value.to_owned());
    }
}

fn normalize_requested_gpu(value: &str) -> String {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        "auto".to_owned()
    } else if trimmed.eq_ignore_ascii_case("auto") || trimmed.eq_ignore_ascii_case("cpu") {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_owned()
    }
}

fn is_language_model_job(job: &CreateJob) -> bool {
    match job.job_type {
        JobType::PromptRefine
        | JobType::ImageVqa
        | JobType::ImageInterleave
        | JobType::VectorGenerate => true,
        JobType::DatasetBatchDescribe | JobType::TrainingCaption => {
            !crate::model_artifacts::portable_binding::model_free_job(&job.job_type, &job.payload)
        }
        JobType::CatalogAnalysis => {
            job.payload
                .get("visionAnalysisEnabled")
                .and_then(Value::as_bool)
                == Some(true)
        }
        _ => false,
    }
}

// Keep GPU-required job types in sync with the native worker dispatch
// (crates/sceneworks-worker/src/lib.rs::run_utility_job) and
// apps/web/src/screens/QueueScreen.jsx::gpuRequiredJobTypes.
// `lora_train` is GPU-required like generation, but its worker capability is
// advertised separately (the dry-run plan validation needs no inference backend;
// real execution is gated per platform in story 1417).
fn job_requires_gpu(job_type: &JobType) -> bool {
    matches!(
        job_type,
        JobType::ImageGenerate
            | JobType::ImageEdit
            | JobType::ImageVqa
            | JobType::ImageInterleave
            | JobType::VectorGenerate
            | JobType::ImageUpscale
            | JobType::ImageDetail
            | JobType::ImageSegment
            | JobType::ImageDepth
            | JobType::ImageDlss5
            | JobType::VideoGenerate
            | JobType::VideoExtend
            | JobType::VideoBridge
            | JobType::VideoUpscale
            | JobType::PersonReplace
            | JobType::LoraTrain
            | JobType::ControlTraining
            | JobType::TrainingCaption
            | JobType::DatasetAnalysis
            | JobType::CatalogAnalysis
            | JobType::DatasetUpscale
            | JobType::DatasetFaceAnalysis
            | JobType::DatasetSubjectMask
            | JobType::FaceLikenessCompare
            | JobType::RefModCreate
            | JobType::RefModBatchCreate
    )
}

fn placeholders_from(start: usize, count: usize) -> String {
    (start..start + count)
        .map(|index| format!("?{index}"))
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod tests;
