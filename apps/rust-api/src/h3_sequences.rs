//! Project-scoped linked sequence preview and dispatch through TimelineExport.

use super::*;
use sceneworks_core::{h3_sequence::H3SequencePlan, project_store::LinkedVideoFamily};

pub(crate) use sceneworks_core::h3_sequence::{H3_SEQUENCE_KEY, LTX_SEQUENCE_KEY};
pub(crate) const H3_SEQUENCE_TIP_KEY: &str = "h3SequenceTipAssetId";
pub(crate) const LTX_SEQUENCE_TIP_KEY: &str = "ltxSequenceTipAssetId";

pub(crate) fn has_private_sequence_fields(payload: &JsonObject) -> bool {
    [
        H3_SEQUENCE_KEY,
        H3_SEQUENCE_TIP_KEY,
        LTX_SEQUENCE_KEY,
        LTX_SEQUENCE_TIP_KEY,
    ]
    .into_iter()
    .any(|key| payload.contains_key(key))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct H3SequenceOptions {
    #[serde(default)]
    audio_feather_samples: u32,
    #[serde(default)]
    commercial_use: bool,
}

pub(crate) async fn preview_h3_sequence(
    State(state): State<AppState>,
    Path((project_id, tip_id)): Path<(String, String)>,
    Query(options): Query<H3SequenceOptions>,
) -> Result<Json<Value>, ApiError> {
    preview_sequence(state, project_id, tip_id, options, LinkedVideoFamily::H3).await
}

pub(crate) async fn preview_ltx_sequence(
    State(state): State<AppState>,
    Path((project_id, tip_id)): Path<(String, String)>,
    Query(options): Query<H3SequenceOptions>,
) -> Result<Json<Value>, ApiError> {
    preview_sequence(state, project_id, tip_id, options, LinkedVideoFamily::Ltx23).await
}

async fn preview_sequence(
    state: AppState,
    project_id: String,
    tip_id: String,
    options: H3SequenceOptions,
    family: LinkedVideoFamily,
) -> Result<Json<Value>, ApiError> {
    let (plan, descendants) = project_call(state, move |store| {
        store.preview_linked_sequence(&project_id, &tip_id, options.audio_feather_samples, family)
    })
    .await?;
    Ok(Json(
        json!({"plan": plan, "descendantAssetIds": descendants}),
    ))
}

pub(crate) async fn export_h3_sequence(
    State(state): State<AppState>,
    Path((project_id, tip_id)): Path<(String, String)>,
    ApiJson(options): ApiJson<H3SequenceOptions>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    export_sequence(state, project_id, tip_id, options, LinkedVideoFamily::H3).await
}

pub(crate) async fn export_ltx_sequence(
    State(state): State<AppState>,
    Path((project_id, tip_id)): Path<(String, String)>,
    ApiJson(options): ApiJson<H3SequenceOptions>,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    export_sequence(state, project_id, tip_id, options, LinkedVideoFamily::Ltx23).await
}

async fn export_sequence(
    state: AppState,
    project_id: String,
    tip_id: String,
    options: H3SequenceOptions,
    family: LinkedVideoFamily,
) -> Result<(StatusCode, Json<JobSnapshot>), ApiError> {
    let (plan, usage_policies) = project_call(state.clone(), {
        let project_id = project_id.clone();
        let tip_id = tip_id.clone();
        move |store| {
            let plan = store.resolve_linked_sequence(
                &project_id,
                &tip_id,
                options.audio_feather_samples,
                family,
            )?;
            let ids = plan
                .takes
                .iter()
                .map(|segment| segment.take.asset_id.clone());
            let policies = crate::yue2_jobs::usage_policies_of(&store, &project_id, ids)?;
            Ok((plan, policies))
        }
    })
    .await?;
    if options.commercial_use {
        crate::yue2_jobs::refuse_commercial_export(&usage_policies)?;
    }
    let (plan_key, tip_key, title) = match family {
        LinkedVideoFamily::H3 => (H3_SEQUENCE_KEY, H3_SEQUENCE_TIP_KEY, "Linked H3 sequence"),
        LinkedVideoFamily::Ltx23 => (
            LTX_SEQUENCE_KEY,
            LTX_SEQUENCE_TIP_KEY,
            "Linked LTX-2.3 sequence",
        ),
    };
    let mut payload = JsonObject::from_iter([
        ("projectId".to_owned(), json!(project_id)),
        (tip_key.to_owned(), json!(tip_id)),
        ("timelineName".to_owned(), json!(title)),
        (
            "audioFeatherSamples".to_owned(),
            json!(options.audio_feather_samples),
        ),
        (
            plan_key.to_owned(),
            serde_json::to_value(plan).map_err(|error| ApiError::internal(error.to_string()))?,
        ),
    ]);
    if options.commercial_use {
        payload.insert("commercialUse".to_owned(), json!(true));
    }
    if !usage_policies.is_empty() {
        payload.insert("usagePolicies".to_owned(), json!(usage_policies));
    }
    let job = create_generation_job(
        state,
        JobType::TimelineExport,
        Some(project_id),
        None,
        payload,
        "auto".to_owned(),
    )
    .await?;
    Ok((StatusCode::CREATED, Json(public_job_snapshot(job))))
}

/// Reject a forged export plan and keep an ordinary retry/duplicate bound to its original
/// branch, source media, audio joins and settings.
pub(crate) async fn revalidate_linked_export(
    state: &AppState,
    original: &JobSnapshot,
    changes: &JsonObject,
) -> Result<(), ApiError> {
    if has_private_sequence_fields(changes) {
        return Err(ApiError::bad_request(
            "Export linked takes from their project sequence.",
        ));
    }
    if original.job_type != JobType::TimelineExport {
        return Ok(());
    }
    let (wire, tip_key, family) = if let Some(wire) = original.payload.get(H3_SEQUENCE_KEY) {
        (wire, H3_SEQUENCE_TIP_KEY, LinkedVideoFamily::H3)
    } else if let Some(wire) = original.payload.get(LTX_SEQUENCE_KEY) {
        (wire, LTX_SEQUENCE_TIP_KEY, LinkedVideoFamily::Ltx23)
    } else {
        return Ok(());
    };
    if !changes.is_empty() {
        return Err(ApiError::bad_request(
            "Start a new linked sequence export to change the branch or its audio settings.",
        ));
    }
    let plan: H3SequencePlan = serde_json::from_value(wire.clone())
        .map_err(|_| ApiError::bad_request("The saved linked sequence plan is invalid."))?;
    let project_id = original
        .project_id
        .clone()
        .ok_or_else(|| ApiError::bad_request("The linked sequence no longer has a project."))?;
    let tip = original
        .payload
        .get(tip_key)
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad_request("The saved linked sequence has no selected take."))?
        .to_owned();
    let current = project_call(state.clone(), move |store| {
        store.resolve_linked_sequence(&project_id, &tip, plan.audio_feather_samples, family)
    })
    .await?;
    if current != plan {
        return Err(ApiError::conflict(
            "A take in the linked sequence changed. Review the current branch before exporting again.",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::support::{create_project, request, test_settings};

    #[tokio::test]
    async fn h3_sequence_route_queues_only_the_authorized_frozen_plan() {
        let temp = tempfile::tempdir().unwrap();
        let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let (status, project) = create_project(app.clone(), "H3 export").await;
        assert_eq!(status, StatusCode::CREATED);
        let project_id = project["id"].as_str().unwrap();
        let root = FsPath::new(project["path"].as_str().unwrap());
        let media_rel = "assets/videos/set/take.mp4";
        let media = root.join(media_rel);
        std::fs::create_dir_all(media.parent().unwrap()).unwrap();
        std::fs::write(&media, b"source media").unwrap();
        let carry =
            root.join(sceneworks_core::project_store::h3_continuity_file_rel("take").unwrap());
        std::fs::create_dir_all(carry.parent().unwrap()).unwrap();
        std::fs::write(&carry, b"owned carry").unwrap();
        state
            .project_store
            .persist_generated_asset(
                project_id,
                "render-job",
                "set",
                &json!({
                    "assetId":"take","type":"video","model":"minimax_h3","mimeType":"video/mp4",
                    "displayName":"Saved take","createdAt":"2026-12-17T00:00:00Z",
                    "mediaPath":media_rel,"width":768,"height":512,
                    "h3Continuity":{"version":1,"digest":"a".repeat(64),"sceneOriginAssetId":"take",
                        "tailFrames":22,"windowFrames":124,"hasAudio":true}
                }),
            )
            .unwrap();
        std::fs::remove_file(carry).unwrap();

        let endpoint = format!("/api/v1/projects/{project_id}/assets/take/h3-sequence");
        let (status, preview) = request(app.clone(), "GET", &endpoint, Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{preview}");
        assert_eq!(preview["plan"]["frameCount"], 124);
        assert_eq!(preview["plan"]["audioSampleCount"], 165333);
        assert!(preview["plan"]["takes"][0].get("mediaSha256").is_none());

        let (status, queued) = request(
            app.clone(),
            "POST",
            &endpoint,
            json!({
                "audioFeatherSamples": 400
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{queued}");
        assert_eq!(queued["type"], "timeline_export");
        assert_eq!(queued["payload"][H3_SEQUENCE_TIP_KEY], "take");
        assert!(queued["payload"].get(H3_SEQUENCE_KEY).is_none());
        let job = state
            .jobs_store
            .get_job(queued["id"].as_str().unwrap())
            .unwrap();
        assert_eq!(
            job.payload[H3_SEQUENCE_KEY]["takes"][0]["mediaSha256"],
            sceneworks_core::hashing::sha256_file(&media).unwrap()
        );

        let (status, denied) = request(
            app,
            "POST",
            "/api/v1/jobs",
            json!({
                "type":"timeline_export","projectId":project_id,"requestedGpu":"auto",
                "payload":job.payload
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            denied["detail"],
            "Export linked takes from their project sequence."
        );
        revalidate_linked_export(&state, &job, &JsonObject::new())
            .await
            .unwrap();
        std::fs::write(media, b"other media!").unwrap();
        let error = revalidate_linked_export(&state, &job, &JsonObject::new())
            .await
            .unwrap_err();
        assert_eq!(error.status, StatusCode::CONFLICT);
    }
}
