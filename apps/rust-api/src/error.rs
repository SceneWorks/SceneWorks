//! The HTTP error type for the rust-api handlers.
//!
//! `ApiError` carries an HTTP status plus a client-facing `detail` string and
//! renders itself as a `{ "detail": ... }` JSON body. It is the single error
//! type every handler returns, with `From` conversions for the two store error
//! families so `?` propagates cleanly. Extracted from `lib.rs` (sc-8890, F-088)
//! so the crate root no longer owns the error type inline.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;

use sceneworks_core::catalog_store::CatalogError;
use sceneworks_core::jobs_store::JobsStoreError;
use sceneworks_core::model_artifacts::external_library::ExternalLibraryUnavailableContext;
use sceneworks_core::project_store::ProjectStoreError;

#[derive(Debug, Clone)]
pub(crate) struct ApiError {
    pub(crate) status: StatusCode,
    pub(crate) detail: String,
    pub(crate) code: Option<&'static str>,
    /// Typed machine-readable context for the codes whose client must ACT on the rejection rather
    /// than print it (sc-19709). Rendered as a `context` object beside `detail`/`code`, so a client
    /// drives its recovery UI from named fields instead of parsing the detail sentence.
    pub(crate) context: Option<serde_json::Value>,
}

impl ApiError {
    pub(crate) fn bad_request(detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            detail: detail.into(),
            context: None,
            code: None,
        }
    }

    pub(crate) fn unauthorized(detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            detail: detail.into(),
            context: None,
            code: None,
        }
    }

    pub(crate) fn forbidden(detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            detail: detail.into(),
            context: None,
            code: None,
        }
    }

    pub(crate) fn payload_too_large(detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            detail: detail.into(),
            context: None,
            code: None,
        }
    }

    pub(crate) fn conflict(detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            detail: detail.into(),
            context: None,
            code: None,
        }
    }

    pub(crate) fn service_unavailable(code: &'static str, detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            detail: detail.into(),
            context: None,
            code: Some(code),
        }
    }

    /// The typed "Installed — external library unavailable" submission-preflight rejection
    /// (sc-19708). 503 because the installation is intact and the request is well-formed: the
    /// operator reconnects the library and retries.
    ///
    /// The `context` payload (sc-19709) is what makes the rejection actionable: the desktop prompt
    /// names the model and the expected library location from those fields, so no client ever
    /// parses `detail` and no raw filesystem error reaches a user.
    pub(crate) fn external_model_library_unavailable(
        detail: impl Into<String>,
        context: &ExternalLibraryUnavailableContext,
    ) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            detail: detail.into(),
            context: serde_json::to_value(context).ok(),
            code: Some(
                sceneworks_core::model_artifacts::external_library::EXTERNAL_LIBRARY_UNAVAILABLE_CODE,
            ),
        }
    }

    /// A typed rejection whose client must act on named fields (the model-library relocation
    /// rejections, sc-19709). Status is the caller's: relocation rejections are 409 because the
    /// request is well-formed but the named library cannot be adopted.
    pub(crate) fn typed(
        status: StatusCode,
        detail: impl Into<String>,
        code: &'static str,
        context: serde_json::Value,
    ) -> Self {
        Self {
            status,
            detail: detail.into(),
            context: Some(context),
            code: Some(code),
        }
    }

    pub(crate) fn model_artifact_conflict(detail: impl Into<String>, code: &'static str) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            detail: detail.into(),
            context: None,
            code: Some(code),
        }
    }

    pub(crate) fn internal(detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            detail: detail.into(),
            context: None,
            code: None,
        }
    }

    fn database_locked(detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            detail: detail.into(),
            context: None,
            code: Some("database_locked"),
        }
    }
}

impl From<JobsStoreError> for ApiError {
    fn from(error: JobsStoreError) -> Self {
        if error.is_database_locked() {
            return Self::database_locked(error.to_string());
        }
        match error {
            JobsStoreError::NotFound(_) => Self {
                status: StatusCode::NOT_FOUND,
                detail: "Record not found".to_owned(),
                context: None,
                code: None,
            },
            JobsStoreError::InvalidStatus(status) => Self {
                status: StatusCode::BAD_REQUEST,
                detail: format!("Unsupported job status: {status}"),
                context: None,
                code: None,
            },
            JobsStoreError::InvalidNumber(field) => {
                Self::bad_request(format!("Invalid numeric value for {field}"))
            }
            JobsStoreError::InvalidRequestedGpu(detail) => Self::bad_request(detail),
            JobsStoreError::RetiredModel(refusal) => crate::jobs::retired_model_error(refusal),
            JobsStoreError::InvalidResultItem(detail) => Self::bad_request(detail),
            JobsStoreError::ReplayUnavailable(reason) => Self::typed(
                StatusCode::CONFLICT,
                "Exact replay is unavailable for this job.",
                "replay_unavailable",
                serde_json::json!({ "reason": reason.reason, "field": reason.field }),
            ),
            JobsStoreError::RetryLimit { max_attempts } => Self {
                status: StatusCode::BAD_REQUEST,
                detail: format!("Job retry limit reached after {max_attempts} attempts."),
                context: None,
                code: None,
            },
            // 409 tells the worker its report lost a race with cancel/sweep/
            // reclaim: abandon the job instead of retrying (sc-4172).
            JobsStoreError::TerminalJobImmutable { job_id, status } => Self {
                status: StatusCode::CONFLICT,
                detail: format!(
                    "Job {job_id} is already {status}; terminal jobs cannot be updated."
                ),
                context: None,
                code: None,
            },
            JobsStoreError::NotJobOwner { job_id } => Self {
                status: StatusCode::CONFLICT,
                detail: format!(
                    "Progress rejected: the reporting worker no longer owns job {job_id}."
                ),
                context: None,
                code: None,
            },
            JobsStoreError::AttemptSuperseded {
                job_id,
                attempt_id,
                reason,
            } => Self::typed(
                StatusCode::CONFLICT,
                format!("Progress rejected: attempt for job {job_id} was superseded ({reason})."),
                "attempt_superseded",
                serde_json::json!({
                    "jobId": job_id,
                    "attemptId": attempt_id,
                    "reason": reason,
                }),
            ),
            JobsStoreError::ConflictingFinalization {
                job_id,
                attempt_id,
                finalization_key,
                detail,
            } => Self::typed(
                StatusCode::CONFLICT,
                format!("Conflicting terminal redelivery for job {job_id}: {detail}"),
                "conflicting_finalization",
                serde_json::json!({
                    "jobId": job_id,
                    "attemptId": attempt_id,
                    "finalizationKey": finalization_key,
                }),
            ),
            // The worker's row went offline and dropped its claims; it answers this code by
            // republishing its whole inventory in the same heartbeat.
            error @ JobsStoreError::PortableSourceClaimsRequired { .. } => {
                Self::model_artifact_conflict(
                    error.to_string(),
                    sceneworks_core::model_artifacts::portable_binding::PORTABLE_SOURCE_CLAIMS_REQUIRED_CODE,
                )
            }
            other => Self::internal(other.to_string()),
        }
    }
}

impl From<ProjectStoreError> for ApiError {
    fn from(error: ProjectStoreError) -> Self {
        match error {
            ProjectStoreError::Conflict(detail) => Self::conflict(detail),
            ProjectStoreError::BadRequest(detail) => Self::bad_request(detail),
            ProjectStoreError::TimelineConflict { code, context } => Self {
                status: StatusCode::CONFLICT,
                detail: "The timeline changed. Review and resolve the conflicting edit.".into(),
                code: Some(code),
                context: Some(context),
            },
            // Field-attributed validation failure (epic 2123 E6): 400 with the stable reason in
            // `code` and the offending input in `context.field`.
            ProjectStoreError::FieldInvalid {
                field,
                code,
                detail,
            } => Self {
                status: StatusCode::BAD_REQUEST,
                detail,
                code: Some(code),
                context: Some(serde_json::json!({ "field": field })),
            },
            ProjectStoreError::NotFound(detail) => Self {
                status: StatusCode::NOT_FOUND,
                detail,
                context: None,
                code: None,
            },
            // A non-writable workspace folder is an environment problem, not a bad
            // request — 507 keeps the actionable, path-naming detail intact and out
            // of the 4xx validation bucket, while still logging server-side for
            // diagnosis (issue #1435 / sc-11855).
            ProjectStoreError::StorageNotWritable(detail) => Self {
                status: StatusCode::INSUFFICIENT_STORAGE,
                detail,
                context: None,
                code: None,
            },
            other => Self::internal(other.to_string()),
        }
    }
}

impl From<CatalogError> for ApiError {
    fn from(error: CatalogError) -> Self {
        match error {
            CatalogError::InvalidCatalog(_) => Self {
                status: StatusCode::BAD_REQUEST,
                detail: "Invalid catalog request".to_owned(),
                context: None,
                code: Some("catalog_invalid"),
            },
            CatalogError::NotFound(_) => Self {
                status: StatusCode::NOT_FOUND,
                detail: "Attached catalog not found".to_owned(),
                context: None,
                code: Some("catalog_not_found"),
            },
            CatalogError::AlreadyExists(_) => Self {
                status: StatusCode::CONFLICT,
                detail: "Catalog location is not empty or is already in use".to_owned(),
                context: None,
                code: Some("catalog_already_exists"),
            },
            CatalogError::Conflict(_) => Self {
                status: StatusCode::CONFLICT,
                detail: "Catalog processing state changed or is active".to_owned(),
                context: None,
                code: Some("catalog_processing_conflict"),
            },
            CatalogError::SourceOverlap => Self {
                status: StatusCode::BAD_REQUEST,
                detail: "Catalog storage and read-only source folders must not overlap".to_owned(),
                context: None,
                code: Some("catalog_source_overlap"),
            },
            CatalogError::ReviewOutOfDate => Self {
                status: StatusCode::CONFLICT,
                detail: "The source or bulk review changed. Refresh before continuing.".to_owned(),
                context: None,
                code: Some("catalog_review_out_of_date"),
            },
            CatalogError::Incompatible { .. } => Self {
                status: StatusCode::CONFLICT,
                detail: "Catalog format is newer than this SceneWorks version supports".to_owned(),
                context: None,
                code: Some("catalog_incompatible"),
            },
            CatalogError::Corrupt { .. } => Self {
                status: StatusCode::UNPROCESSABLE_ENTITY,
                detail: "Catalog files are invalid or corrupt".to_owned(),
                context: None,
                code: Some("catalog_corrupt"),
            },
            CatalogError::Io(_) | CatalogError::Sqlite(_) | CatalogError::Json(_) => Self {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                detail: "Catalog operation failed".to_owned(),
                context: None,
                code: Some("catalog_operation_failed"),
            },
        }
    }
}

/// So a handler whose error type is a raw [`Response`] — one that must also be able to answer with
/// the body shape the JSON extractor's own rejection uses — can still `?` on an [`ApiError`]
/// (sc-24029).
impl From<ApiError> for Response {
    fn from(error: ApiError) -> Self {
        error.into_response()
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let correlation_id = (self.status == StatusCode::INTERNAL_SERVER_ERROR)
            .then(|| uuid::Uuid::new_v4().to_string());
        // Make every 5xx leave a server-side trace (it previously returned `{detail}`
        // to the client and logged nothing). Expected/normal typed 4xx domain errors
        // stay at debug to avoid drowning the error level in routine validation noise.
        if self.status.is_server_error() {
            tracing::error!(
                correlation_id = correlation_id.as_deref(),
                event = "api_error",
                status = self.status.as_u16(),
                detail = %self.detail,
                "API request failed"
            );
        } else if self.status.is_client_error() {
            tracing::debug!(
                event = "api_error",
                status = self.status.as_u16(),
                detail = %self.detail,
            );
        }
        let detail = if correlation_id.is_some() {
            // Preserve intentional typed recovery messages using fixed public
            // summaries, never a caller's diagnostic detail or context.
            match self.code {
                Some(crate::workflows::ASSET_WORKFLOW_CODE_UNREADABLE) => {
                    crate::workflows::ASSET_WORKFLOW_UNREADABLE_DETAIL
                }
                Some(crate::workflows::INSPECT_CODE_READ_FAILED) => {
                    crate::workflows::INSPECT_READ_FAILED_DETAIL
                }
                _ => "An internal error occurred",
            }
            .to_owned()
        } else {
            self.detail
        };
        let mut body = match self.code {
            Some(code) => json!({ "detail": detail, "code": code }),
            None => json!({ "detail": detail }),
        };
        if correlation_id.is_none() {
            if let (Some(object), Some(context)) = (body.as_object_mut(), self.context) {
                if let Some(field) = context.get("field") {
                    object.insert("field".to_owned(), field.clone());
                }
                object.insert("context".to_owned(), context);
            }
        }
        if let Some(id) = correlation_id {
            body["correlationId"] = json!(id);
        }
        (self.status, Json(body)).into_response()
    }
}

impl From<sceneworks_core::request_validation::ValidationRefusal> for ApiError {
    fn from(error: sceneworks_core::request_validation::ValidationRefusal) -> Self {
        let mut context = *error.context;
        context["field"] = json!(error.field);
        Self::typed(StatusCode::BAD_REQUEST, error.detail, error.code, context)
    }
}

impl From<sceneworks_core::admission::AdmissionRefusal> for ApiError {
    fn from(refusal: sceneworks_core::admission::AdmissionRefusal) -> Self {
        if let Some(replay) = refusal.replay_unavailable {
            return Self::typed(
                StatusCode::CONFLICT,
                refusal.message,
                "replay_unavailable",
                json!({
                    "reason": replay.reason,
                    "field": replay.field,
                    "reasonCode": refusal.reason_code,
                    "admissionPhase": refusal.admission_phase,
                    "bindingPhase": refusal.binding_phase,
                    "domain": refusal.domain,
                    "neededBytes": refusal.needed_bytes,
                    "availableBytes": refusal.available_bytes,
                    "reserveBytes": refusal.reserve_bytes,
                    "triedTiers": refusal.tried_tiers,
                    "suggestions": refusal.suggestions,
                }),
            );
        }
        let mut context = json!({
            "reasonCode": refusal.reason_code,
            "admissionPhase": refusal.admission_phase,
            "bindingPhase": refusal.binding_phase,
            "domain": refusal.domain,
            "neededBytes": refusal.needed_bytes,
            "availableBytes": refusal.available_bytes,
            "reserveBytes": refusal.reserve_bytes,
            "triedTiers": refusal.tried_tiers,
            "suggestions": refusal.suggestions,
        });
        if let Some(obj) = context.as_object_mut() {
            if let Some(model) = refusal.model {
                obj.insert("model".to_owned(), json!(model));
            }
            if let Some(tier) = refusal.tier {
                obj.insert("tier".to_owned(), json!(tier));
            }
            if let Some(backend) = refusal.backend {
                obj.insert("backend".to_owned(), json!(backend));
            }
            if let Some(minimum_bytes) = refusal.minimum_bytes {
                obj.insert("minimumBytes".to_owned(), json!(minimum_bytes));
            }
            if let Some(budget_bytes) = refusal.budget_bytes {
                obj.insert("budgetBytes".to_owned(), json!(budget_bytes));
            }
            if let Some(basis) = refusal.basis {
                obj.insert("basis".to_owned(), json!(basis));
            }
        }
        Self::typed(
            StatusCode::BAD_REQUEST,
            refusal.message,
            "admission_refused",
            context,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_lock_maps_to_machine_readable_api_code() {
        let sqlite = rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
            Some("wording is deliberately irrelevant".to_owned()),
        );
        let error = ApiError::from(JobsStoreError::Sqlite(sqlite));
        assert_eq!(error.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(error.code, Some("database_locked"));
    }

    #[test]
    fn project_conflicts_use_the_variant_not_the_message_prefix() {
        let conflict = ApiError::from(ProjectStoreError::Conflict("A stale mutation".into()));
        assert_eq!(conflict.status, StatusCode::CONFLICT);
        assert_eq!(conflict.detail, "A stale mutation");
        let bad_request = ApiError::from(ProjectStoreError::BadRequest(
            "Film draft revision conflict: user-supplied wording".into(),
        ));
        assert_eq!(bad_request.status, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn service_unavailable_preserves_the_callers_machine_code() {
        let error = ApiError::service_unavailable("other_service_unavailable", "Retry later");
        assert_eq!(error.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error.code, Some("other_service_unavailable"));
        assert_eq!(error.detail, "Retry later");
    }

    #[test]
    fn admission_refusal_maps_to_typed_api_error_with_structured_context() {
        let refusal = sceneworks_core::admission::AdmissionRefusal::insufficient_memory(
            "flux1_dev",
            "bf16",
            sceneworks_core::admission::AdmissionPhase::Plan,
            "denoise",
            sceneworks_core::admission::BudgetDomain::UnifiedMemory,
            18 * 1024 * 1024 * 1024,
            12 * 1024 * 1024 * 1024,
            2 * 1024 * 1024 * 1024,
            vec!["resident".to_owned()],
            Vec::new(),
        );
        let api_err = ApiError::from(refusal.clone());
        assert_eq!(api_err.status, StatusCode::BAD_REQUEST);
        assert_eq!(api_err.code, Some("admission_refused"));
        assert_eq!(api_err.detail, refusal.message);
        let ctx = api_err.context.expect("typed admission refusal context");
        assert_eq!(ctx["reasonCode"], json!("insufficient_memory"));
        assert_eq!(ctx["bindingPhase"], json!("denoise"));
        assert_eq!(ctx["domain"], json!("unified_memory"));
        assert!(ctx["suggestions"].as_array().is_some_and(|s| !s.is_empty()));

        let replay_refusal = sceneworks_core::admission::AdmissionRefusal::replay_unavailable(
            "flux1_dev",
            sceneworks_core::admission::AdmissionPhase::Run,
            "denoise",
            sceneworks_core::admission::BudgetDomain::UnifiedMemory,
            18 * 1024 * 1024 * 1024,
            12 * 1024 * 1024 * 1024,
            2 * 1024 * 1024 * 1024,
            vec!["resident".to_owned()],
            sceneworks_core::execution_receipt::ReplayUnavailable::new(
                "quality_rung_unavailable",
                "advanced.memoryStrategy.rung",
            ),
            "pinned rung does not fit",
        );
        let replay_err = ApiError::from(replay_refusal);
        assert_eq!(replay_err.status, StatusCode::CONFLICT);
        assert_eq!(replay_err.code, Some("replay_unavailable"));
        let replay_ctx = replay_err.context.expect("replay context");
        assert_eq!(replay_ctx["reason"], json!("quality_rung_unavailable"));
        assert_eq!(replay_ctx["field"], json!("advanced.memoryStrategy.rung"));
    }
}
