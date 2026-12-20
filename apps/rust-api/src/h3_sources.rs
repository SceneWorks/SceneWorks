//! Authorize the separate MiniMax-H3 motion, appearance and end inputs before queueing.

use super::*;
use sceneworks_core::options::h3_continuity::{
    h3_continuity_authored, h3_continuity_options, H3ContinuitySource, H3ProtectionOptions,
    H3SceneSelection, H3_CONTINUITY_END_KEY, H3_CONTINUITY_SCENE_KEY, H3_CONTINUITY_SOURCE_KEY,
};
use sceneworks_core::project_store::H3_CONTINUITY_INPUTS_KEY;
use sceneworks_core::video_request::VideoRequest;

pub(crate) const INPUT_KEYS: [&str; 3] = [
    H3_CONTINUITY_SOURCE_KEY,
    H3_CONTINUITY_SCENE_KEY,
    H3_CONTINUITY_END_KEY,
];

fn input_identity(snapshot: &H3ContinuitySource) -> Value {
    json!({
        "assetId": snapshot.asset_id,
        "projectId": snapshot.project_id,
        "digest": snapshot.digest,
    })
}

fn input_identities(payload: &JsonObject) -> JsonObject {
    INPUT_KEYS
        .into_iter()
        .filter_map(|key| {
            let snapshot: H3ContinuitySource =
                serde_json::from_value(payload.get(key)?.clone()).ok()?;
            Some((key.to_owned(), input_identity(&snapshot)))
        })
        .collect()
}

/// The asset recipe keeps just the original identities after the jobs database ages out.
/// Replace any worker-supplied fact with the server's durable job bindings.
pub(crate) fn stamp_h3_input_history(payload: &JsonObject, writes: &mut [Value]) {
    for fact in writes.iter_mut().filter_map(Value::as_object_mut) {
        fact.remove(H3_CONTINUITY_INPUTS_KEY);
        if fact.contains_key("h3Continuity") {
            fact.insert(
                H3_CONTINUITY_INPUTS_KEY.to_owned(),
                Value::Object(input_identities(payload)),
            );
        }
    }
}

async fn saved_recipe_identities(
    state: &AppState,
    project_id: &str,
    recipe_asset_id: String,
) -> Result<JsonObject, ApiError> {
    let (saved, job_id) = project_call(state.clone(), {
        let project_id = project_id.to_owned();
        move |store| store.h3_recipe_input_history(&project_id, &recipe_asset_id)
    })
    .await?;
    if let Some(saved) = saved {
        return Ok(saved);
    }
    // SW-7531 stored source commitments on the job only. Older recipes retain that protection
    // wherever the originating job still exists.
    let Some(job_id) = job_id else {
        return Ok(JsonObject::new());
    };
    let original = store_call(state.clone(), move |store, _| {
        match store.get_job(&job_id) {
            Ok(job) => Ok(Some(job)),
            Err(JobsStoreError::NotFound(_)) => Ok(None),
            Err(error) => Err(error),
        }
    })
    .await?;
    Ok(original
        .filter(|job| job.project_id.as_deref() == Some(project_id))
        .map_or_else(JsonObject::new, |job| input_identities(&job.payload)))
}

fn authorize_input(
    store: &ProjectStore,
    project_id: &str,
    asset_id: &str,
    request: &VideoRequest,
    role: &str,
    expected: &JsonObject,
) -> Result<H3ContinuitySource, ProjectStoreError> {
    let (file, attached, asset) = store.open_h3_continuity_with_asset(project_id, asset_id)?;
    if asset.pointer("/recipe/model").and_then(Value::as_str) != Some(request.model.as_str())
        || asset.pointer("/file/width").and_then(Value::as_u64) != Some(u64::from(request.width))
        || asset.pointer("/file/height").and_then(Value::as_u64) != Some(u64::from(request.height))
    {
        return Err(ProjectStoreError::BadRequest(
            "Linked H3 inputs require the same model and frame size. Match those settings or choose another take.".to_owned(),
        ));
    }
    if role == H3_CONTINUITY_SCENE_KEY && attached.legacy_end_held_scene() {
        return Err(ProjectStoreError::BadRequest(
            "This legacy scene ends on another take's held anchor. Choose a different scene take or render a scene reset to save a clean tail.".to_owned(),
        ));
    }
    let has_scene_tail = attached.scene_tail_available();
    let snapshot = H3ContinuitySource {
        project_id: project_id.to_owned(),
        asset_id: asset_id.to_owned(),
        digest: attached.digest,
        tail_frames: attached.tail_frames as u32,
        window_frames: attached.window_frames as u32,
        has_audio: attached.has_audio,
        state_bytes: file.metadata()?.len(),
        head_frames: attached.head_frames.map(|frames| frames as u32),
        has_scene_tail: Some(has_scene_tail),
        scene_origin_asset_id: Some(attached.scene_origin_asset_id),
    };
    if expected
        .get(role)
        .is_some_and(|original| original != &input_identity(&snapshot))
    {
        let source = match role {
            H3_CONTINUITY_SOURCE_KEY => "parent",
            H3_CONTINUITY_SCENE_KEY => "scene anchor",
            _ => "end anchor",
        };
        return Err(ProjectStoreError::BadRequest(format!(
            "The linked H3 {source} changed since this recipe was saved. Select the original take or submit a new continuation from the current take.",
        )));
    }
    Ok(snapshot)
}

fn verify_scene(
    settings: Option<&H3ProtectionOptions>,
    parent: Option<&H3ContinuitySource>,
    selected: Option<&H3ContinuitySource>,
) -> Result<(), ProjectStoreError> {
    if let Some(settings) = settings.filter(|settings| settings.needs_scene_tail()) {
        let source = match settings.scene {
            H3SceneSelection::Inherit => parent,
            H3SceneSelection::Replace => selected,
            H3SceneSelection::Reset => None,
        };
        if !source.is_some_and(|snapshot| snapshot.has_scene_tail == Some(true)) {
            return Err(ProjectStoreError::BadRequest(
                "This take has no clean scene tail. Choose the initial scene take, select the Origin anchor, or render a scene reset to save a clean tail.".to_owned(),
            ));
        }
    }
    Ok(())
}

pub(crate) async fn bind_h3_continuity_source(
    state: &AppState,
    project_id: Option<&str>,
    payload: &mut JsonObject,
    replay_payload: Option<&JsonObject>,
) -> Result<(), ApiError> {
    for key in INPUT_KEYS {
        if payload.remove(key).is_some() {
            // Retry/duplicate shallow-merge over the previous payload and must clear old roles.
            payload.insert(key.to_owned(), Value::Null);
        }
    }
    let recipe_asset_id = payload
        .remove("h3RecipeAssetId")
        .and_then(|value| value.as_str().map(str::to_owned));
    if !h3_continuity_authored(payload) {
        return Ok(());
    }
    let request = VideoRequest::from_payload(payload);
    let Some(options) = h3_continuity_options(
        payload,
        &request.model,
        &request.mode,
        Some(request.frame_count()),
    )
    .map_err(ApiError::bad_request)?
    else {
        return Ok(());
    };
    let project_id = project_id
        .ok_or_else(|| ApiError::bad_request("Linked H3 continuity requires a project"))?
        .to_owned();
    let expected = if let Some(original) = replay_payload {
        let expected = input_identities(original);
        if h3_continuity_authored(original)
            && original.get("mode").and_then(Value::as_str) == Some("extend_clip")
            && !expected.contains_key(H3_CONTINUITY_SOURCE_KEY)
        {
            return Err(ApiError::bad_request(
                "This linked recipe has no verified parent identity. Submit a new continuation from the chosen take or use ordinary Extend.",
            ));
        }
        expected
    } else if let Some(recipe_id) = recipe_asset_id {
        saved_recipe_identities(state, &project_id, recipe_id).await?
    } else {
        JsonObject::new()
    };
    let snapshots = project_call(state.clone(), move |store| {
        let motion = if let Some(overlap) = options.overlap {
            let source_id = request.source_clip_asset_id.as_deref().ok_or_else(|| {
                ProjectStoreError::BadRequest(
                    "Choose a source take with saved linked H3 state or use ordinary Extend.".to_owned(),
                )
            })?;
            let snapshot = authorize_input(&store, &project_id, source_id, &request,
                H3_CONTINUITY_SOURCE_KEY, &expected)?;
            overlap.validate_source(snapshot.tail_frames, snapshot.window_frames, snapshot.has_audio)
                .map_err(ProjectStoreError::BadRequest)?;
            Some(snapshot)
        } else {
            None
        };
        let scene = options.protection.as_ref().and_then(|settings| settings.scene_asset_id.as_deref())
            .map(|id| authorize_input(&store, &project_id, id, &request, H3_CONTINUITY_SCENE_KEY, &expected))
            .transpose()?;
        verify_scene(options.protection.as_ref(), motion.as_ref(), scene.as_ref())?;
        let end = options.end_anchor.as_ref().map(|anchor| {
            let snapshot = authorize_input(&store, &project_id, &anchor.asset_id, &request,
                H3_CONTINUITY_END_KEY, &expected)?;
            anchor.validate_source(snapshot.head_frames, snapshot.has_audio)
                .map_err(ProjectStoreError::BadRequest)?;
            Ok::<_, ProjectStoreError>(snapshot)
        }).transpose()?;
        if let Some(replaces) = options.replaces_asset_id.as_deref() {
            let (prior, _) = store.get_h3_take(&project_id, replaces)?;
            if prior.parent_asset_id.as_deref() != motion.as_ref().map(|source| source.asset_id.as_str()) {
                return Err(ProjectStoreError::BadRequest(
                    "Regenerate a linked take from the same motion parent to replace it. Use Continue from another parent to start a branch.".to_owned(),
                ));
            }
        }
        Ok([motion, scene, end])
    }).await?;
    for (key, snapshot) in INPUT_KEYS.into_iter().zip(snapshots) {
        if let Some(snapshot) = snapshot {
            payload.insert(
                key.to_owned(),
                serde_json::to_value(snapshot)
                    .map_err(|error| ApiError::internal(error.to_string()))?,
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::support::{create_project, request, test_settings};
    use sceneworks_core::hashing::{sha256_bytes, sha256_digest_from_hex};
    use sceneworks_core::project_store::h3_continuity_file_rel;

    fn saved_take(
        state: &AppState,
        project: &Value,
        id: &str,
        bytes: &[u8],
        bindings: Option<&JsonObject>,
    ) {
        let project_id = project["id"].as_str().unwrap();
        let root = FsPath::new(project["path"].as_str().unwrap());
        let carry = root.join(h3_continuity_file_rel(id).unwrap());
        std::fs::create_dir_all(carry.parent().unwrap()).unwrap();
        let digest = sha256_bytes(bytes);
        let mut encoded = bytes.to_vec();
        encoded.extend(sha256_digest_from_hex(&digest).unwrap());
        std::fs::write(carry, encoded).unwrap();
        let mut facts = [json!({
            "assetId":id,"type":"video","model":"minimax_h3","mimeType":"video/mp4",
            "displayName":id,"createdAt":"2026-12-17T00:00:00Z",
            "mediaPath":format!("assets/videos/set/{id}.mp4"),"width":768,"height":512,
            "h3Continuity":{"version":2,"digest":digest,"sceneOriginAssetId":id,
                "tailFrames":22,"headFrames":22,"windowFrames":124,"hasAudio":false,
                "hasSceneTail":true}
        })];
        if let Some(bindings) = bindings {
            stamp_h3_input_history(bindings, &mut facts);
        }
        state
            .project_store
            .persist_generated_asset(project_id, "job", "set", &facts[0])
            .unwrap();
    }

    #[tokio::test]
    async fn protected_h3_recipe_freezes_motion_scene_and_end_in_project_history() {
        let temp = tempfile::tempdir().unwrap();
        let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let (_, project) = create_project(app.clone(), "Protected H3").await;
        let (_, foreign) = create_project(app.clone(), "Different project").await;
        let project_id = project["id"].as_str().unwrap();
        for id in ["motion", "scene", "end"] {
            saved_take(&state, &project, id, id.as_bytes(), None);
        }
        saved_take(&state, &foreign, "foreign-end", b"foreign", None);
        let payload = json!({
            "model":"minimax_h3","mode":"extend_clip","prompt":"keep moving",
            "sourceClipAssetId":"motion","width":768,"height":512,"duration":5.1667,"fps":24,
            "advanced":{"h3Continuity":{"overlapFrames":22,"audioHoldFrames":0,
                "captureHeadFrames":22,
                "protection":{"scene":"replace","sceneAssetId":"scene",
                    "front":{"frame":"tail","startStep":2}},
                "endAnchor":{"assetId":"end","frames":22}}}
        });
        let mut foreign_input = payload.clone();
        foreign_input["advanced"]["h3Continuity"]["endAnchor"]["assetId"] = json!("foreign-end");
        assert_eq!(
            bind_h3_continuity_source(
                &state,
                Some(project_id),
                foreign_input.as_object_mut().unwrap(),
                None
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::NOT_FOUND
        );
        let mut bound = payload.as_object().unwrap().clone();
        bind_h3_continuity_source(&state, Some(project_id), &mut bound, None)
            .await
            .unwrap();
        for (key, id) in INPUT_KEYS.into_iter().zip(["motion", "scene", "end"]) {
            assert_eq!(bound[key]["assetId"], id);
            assert_eq!(bound[key]["projectId"], project_id);
        }
        saved_take(&state, &project, "saved-recipe", b"take", Some(&bound));

        let route = format!("/api/v1/projects/{project_id}/assets");
        let (status, detail) = request(
            app.clone(),
            "GET",
            &format!("{route}/saved-recipe"),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(detail["h3Continuity"]["sceneOriginAssetId"], "saved-recipe");
        assert!(detail.pointer("/lineage/h3Inputs").is_none());

        let project_path = FsPath::new(project["path"].as_str().unwrap());
        let db = rusqlite::Connection::open(project_path.join("project.db")).unwrap();
        let indexed: String = db
            .query_row(
                "select asset_json from assets where id = 'saved-recipe'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(!indexed.contains(H3_CONTINUITY_INPUTS_KEY));
        // Emulate the cached envelope from an earlier build. Both indexed shapes still sanitize.
        db.execute(
            "update assets set asset_json = json_set(asset_json, '$.lineage.h3Inputs', json(?1)) where id = 'saved-recipe'",
            rusqlite::params![serde_json::to_string(&input_identities(&bound)).unwrap()],
        ).unwrap();
        for url in [route.clone(), format!("{route}?view=summary")] {
            let (status, assets) = request(app.clone(), "GET", &url, Value::Null).await;
            assert_eq!(status, StatusCode::OK, "{assets}");
            let saved = assets
                .as_array()
                .unwrap()
                .iter()
                .find(|asset| asset["id"] == "saved-recipe")
                .unwrap();
            assert_eq!(saved["h3Continuity"]["sceneOriginAssetId"], "saved-recipe");
            assert!(saved.pointer("/lineage/h3Inputs").is_none());
        }
        let (status, _) = request(
            app, "GET", &format!("/api/v1/projects/{project_id}/files/assets/videos/set/saved-recipe.sceneworks.json"),
            Value::Null,
        ).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        // The privately persisted bindings still verify all three roles during recipe replay.
        let mut replay = payload.as_object().unwrap().clone();
        replay.insert("h3RecipeAssetId".to_owned(), json!("saved-recipe"));
        let mut intact = replay.clone();
        bind_h3_continuity_source(&state, Some(project_id), &mut intact, None)
            .await
            .unwrap();
        saved_take(&state, &project, "scene", b"other", None);
        let error = bind_h3_continuity_source(&state, Some(project_id), &mut replay, None)
            .await
            .unwrap_err();
        assert!(
            error.detail.contains("scene anchor changed"),
            "{}",
            error.detail
        );
    }
}
