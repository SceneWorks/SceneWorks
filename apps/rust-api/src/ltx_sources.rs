//! Resolve LTX-2.3 continuity inputs and decoded guides through owned project video assets.

use super::*;
use sceneworks_core::admission::ltx_guides::{ltx_guide_host_bytes, LTX_GUIDE_FRAME_COUNTS_KEY};
use sceneworks_core::options::ltx_continuity::{
    ltx23_video_span, ltx_continuity_authored, ltx_continuity_options, LtxContinuitySource,
    LTX23_CONTINUITY_MODEL, LTX_CONTINUITY_END_KEY, LTX_CONTINUITY_SCENE_KEY,
    LTX_CONTINUITY_SOURCE_KEY,
};
use sceneworks_core::options::video_windows::{video_windows_options, VideoWindowFamily};
use sceneworks_core::project_store::{LTX_CONTINUITY_ATTACHMENT_KEY, LTX_CONTINUITY_INPUTS_KEY};
use sceneworks_core::video_request::VideoRequest;

pub(crate) const INPUT_KEYS: [&str; 3] = [
    LTX_CONTINUITY_SOURCE_KEY,
    LTX_CONTINUITY_SCENE_KEY,
    LTX_CONTINUITY_END_KEY,
];

fn identity(source: &LtxContinuitySource) -> Value {
    json!({"projectId":source.project_id, "assetId":source.asset_id, "digest":source.digest})
}

fn identities(payload: &JsonObject) -> JsonObject {
    INPUT_KEYS
        .into_iter()
        .filter_map(|key| {
            let source: LtxContinuitySource =
                serde_json::from_value(payload.get(key)?.clone()).ok()?;
            Some((key.to_owned(), identity(&source)))
        })
        .collect()
}

pub(crate) fn stamp_ltx_input_history(payload: &JsonObject, writes: &mut [Value]) {
    for fact in writes.iter_mut().filter_map(Value::as_object_mut) {
        fact.remove(LTX_CONTINUITY_INPUTS_KEY);
        if fact.contains_key(LTX_CONTINUITY_ATTACHMENT_KEY) {
            fact.insert(
                LTX_CONTINUITY_INPUTS_KEY.to_owned(),
                Value::Object(identities(payload)),
            );
        }
    }
}

fn authorize(
    store: &ProjectStore,
    project_id: &str,
    asset_id: &str,
    request: &VideoRequest,
    options_fps: u32,
) -> Result<LtxContinuitySource, ProjectStoreError> {
    let (file, attachment, asset) = store.open_ltx_continuity_with_asset(project_id, asset_id)?;
    let dimension = |key: &str| {
        asset
            .get("file")
            .and_then(|file| file.get(key))
            .and_then(Value::as_u64)
    };
    if attachment.fps != options_fps
        || dimension("width") != Some(u64::from(request.width))
        || dimension("height") != Some(u64::from(request.height))
    {
        return Err(ProjectStoreError::BadRequest(
            "Linked LTX-2.3 inputs require the same frame size and frame rate. Match those settings or choose a different take.".to_owned(),
        ));
    }
    Ok(LtxContinuitySource {
        project_id: project_id.to_owned(),
        asset_id: asset_id.to_owned(),
        digest: attachment.digest,
        fps: attachment.fps,
        width: request.width,
        height: request.height,
        start_frame: attachment.start_frame,
        tail_frames: attachment.tail_frames as u32,
        window_frames: attachment.window_frames as u32,
        has_audio: attachment.has_audio,
        state_bytes: file.metadata()?.len(),
        head_frames: attachment.head_frames.map(|frames| frames as u32),
        scene_origin_asset_id: Some(attachment.scene_origin_asset_id),
    })
}

pub(crate) async fn bind_ltx_continuity_sources(
    state: &AppState,
    project_id: Option<&str>,
    payload: &mut JsonObject,
    original: Option<&JsonObject>,
) -> Result<(), ApiError> {
    for key in INPUT_KEYS {
        if payload.contains_key(key) {
            // The store merges over an older payload when queuing a retry.
            payload.insert(key.to_owned(), Value::Null);
        }
    }
    let recipe_id = payload
        .remove("ltxRecipeAssetId")
        .and_then(|value| value.as_str().map(str::to_owned));
    if !ltx_continuity_authored(payload) {
        return Ok(());
    }
    let request = VideoRequest::from_payload(payload);
    let Some(options) = ltx_continuity_options(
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
        .ok_or_else(|| ApiError::bad_request("Linked LTX-2.3 continuity requires a project."))?;
    if payload
        .get("projectId")
        .is_some_and(|value| value.as_str() != Some(project_id))
    {
        return Err(ApiError::bad_request(
            "Linked LTX-2.3 inputs must stay in the owning project.",
        ));
    }

    let project_id = project_id.to_owned();
    let original_identities = original
        .filter(|original| ltx_continuity_authored(original))
        .map(|original| {
            let previous = VideoRequest::from_payload(original);
            let settings = ltx_continuity_options(
                original, &previous.model, &previous.mode, Some(previous.frame_count()),
            ).map_err(ApiError::bad_request)?.ok_or_else(|| {
                ApiError::bad_request("The saved LTX-2.3 recipe has no valid continuity settings.")
            })?;
            let frozen = identities(original);
            let required = [
                settings.overlap.is_some(), settings.scene.asset_id.is_some(),
                settings.end_anchor.is_some(),
            ];
            if INPUT_KEYS.into_iter().zip(required).any(|(key, required)| {
                required && !frozen.contains_key(key)
            }) {
                return Err(ApiError::bad_request(
                    "The saved LTX-2.3 recipe has no verified input identity. Submit a new take with the selected inputs.",
                ));
            }
            Ok(frozen)
        })
        .transpose()?;
    let snapshots = project_call(state.clone(), move |store| {
        let exact_recipe = recipe_id.is_some();
        let expected = match (original_identities, recipe_id) {
            (Some(expected), None) => Some(expected),
            (None, None) => None,
            (None, Some(recipe)) => Some(store.ltx_recipe_input_history(&project_id, &recipe)?),
            (Some(_), Some(_)) => return Err(ProjectStoreError::BadRequest(
                "Open the saved LTX-2.3 recipe directly to replay it.".to_owned(),
            )),
        };
        let lookup = |asset_id: &str| authorize(&store, &project_id, asset_id, &request, options.fps);
        let motion = options.overlap.map(|overlap| {
            let id = request.source_clip_asset_id.as_deref().ok_or_else(|| {
                ProjectStoreError::BadRequest(
                    "Choose a saved LTX-2.3 parent take or use ordinary Extend.".to_owned(),
                )
            })?;
            let source = lookup(id)?;
            overlap.validate_source(source.tail_frames, source.window_frames, source.has_audio)
                .map_err(ProjectStoreError::BadRequest)?;
            Ok::<_, ProjectStoreError>(source)
        }).transpose()?;
        let scene = options.scene.asset_id.as_deref().map(lookup).transpose()?;
        let end = options.end_anchor.as_ref().map(|anchor| {
            let source = lookup(&anchor.asset_id)?;
            anchor.validate_source(source.head_frames, source.has_audio)
                .map_err(ProjectStoreError::BadRequest)?;
            Ok::<_, ProjectStoreError>(source)
        }).transpose()?;
        if let Some(replaces) = options.replaces_asset_id.as_deref() {
            let (prior, _) = store.get_ltx_take(&project_id, replaces)?;
            if prior.parent_asset_id.as_deref() != motion.as_ref().map(|source| source.asset_id.as_str()) {
                return Err(ProjectStoreError::BadRequest(
                    "Regenerate a take from the same motion parent. Continue from another parent to start a branch.".to_owned(),
                ));
            }
        }
        let snapshots = [motion, scene, end];
        if let Some(expected) = expected {
            for ((key, role), snapshot) in INPUT_KEYS.into_iter()
                .zip(["parent", "scene", "end anchor"]).zip(&snapshots)
            {
                let before = expected.get(key);
                if (exact_recipe || before.is_some()) && before != snapshot.as_ref().map(identity).as_ref() {
                    return Err(ProjectStoreError::BadRequest(format!(
                        "The saved LTX-2.3 {role} changed. Select the original take or submit a new continuation."
                    )));
                }
            }
        }
        Ok(snapshots)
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

/// Price decoded guides using the owning project's recorded video frame counts.
pub(crate) async fn bind_ltx_guide_frame_counts(
    state: &AppState,
    project_id: Option<&str>,
    payload: &mut JsonObject,
) -> Result<(), ApiError> {
    if payload.contains_key(LTX_GUIDE_FRAME_COUNTS_KEY) {
        // Retry and duplicate shallow-merge over what the previous attempt saved.
        payload.insert(LTX_GUIDE_FRAME_COUNTS_KEY.to_owned(), Value::Null);
    }
    if payload.get("model").and_then(Value::as_str) != Some(LTX23_CONTINUITY_MODEL) {
        return Ok(());
    }
    let Some(guides) = payload
        .get("sourceClipAssetIds")
        .and_then(Value::as_array)
        .filter(|ids| !ids.is_empty())
    else {
        return Ok(());
    };

    let request = VideoRequest::from_payload(payload);
    let windows = video_windows_options(payload, &request.model, &request.mode)
        .map_err(ApiError::bad_request)?;
    let continuous = windows
        .as_ref()
        .is_some_and(|options| options.family == VideoWindowFamily::Ltx23);
    if !continuous && !ltx_continuity_authored(payload) {
        return Ok(());
    }
    if request.source_clip_asset_ids.len() != guides.len() {
        return Err(ApiError::bad_request(
            "Each LTX-2.3 guide must identify a project video.",
        ));
    }
    let project_id = project_id
        .filter(|&id| payload.get("projectId").and_then(Value::as_str) == Some(id))
        .ok_or_else(|| ApiError::bad_request("LTX-2.3 guides must belong to the owning project."))?
        .to_owned();
    let physical_frames = windows.as_ref().map_or_else(
        || request.frame_count(),
        |options| options.largest_window_frames(),
    );
    let (width, height) = (request.width, request.height);
    let counts = project_call(state.clone(), move |store| {
        request
            .source_clip_asset_ids
            .iter()
            .map(|id| {
                let asset = store.get_asset(&project_id, id)?;
                let media_path = asset
                    .pointer("/file/path")
                    .and_then(Value::as_str)
                    .filter(|_| {
                        matches!(asset.get("type").and_then(Value::as_str), Some("video" | "render"))
                            && asset.pointer("/status/trashed").and_then(Value::as_bool) != Some(true)
                    })
                    .ok_or_else(|| ProjectStoreError::BadRequest(
                        "Select an available project video as the LTX-2.3 guide.".to_owned(),
                    ))?;
                store.project_file(&project_id, media_path)?;
                let count = asset
                    .pointer("/file/frameCount")
                    .and_then(Value::as_u64)
                    .map(|frames| {
                        u32::try_from(frames).map_err(|_| ProjectStoreError::BadRequest(
                            "The selected LTX-2.3 guide exceeds the supported frame count.".to_owned(),
                        ))
                    })
                    .transpose()?;
                if continuous && count.is_some_and(|frames| !ltx23_video_span(frames)) {
                    return Err(ProjectStoreError::BadRequest(
                        "Continuous LTX-2.3 guides require a frame count of 8n+1, up to 1025. Trim the guide or choose another clip.".to_owned(),
                    ));
                }
                Ok(count)
            })
            .collect::<Result<Vec<_>, _>>()
    })
    .await?;
    ltx_guide_host_bytes(width, height, physical_frames, &counts).map_err(ApiError::bad_request)?;
    payload.insert(LTX_GUIDE_FRAME_COUNTS_KEY.to_owned(), json!(counts));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::support::{create_project, request, test_settings};
    use sceneworks_core::hashing::{hex, sha256_digest_from_hex};
    use sceneworks_core::project_store::ltx_carry_test_types::{
        LtxCarryEndSettings, LtxCarryGeometry, LtxCarryMetadata, LtxCarryOverlapSettings,
        LtxCarrySampling, LtxCarryStageBuffers, LtxCarryState,
    };
    use sceneworks_core::project_store::ltx_continuity_file_rel;

    fn save_take(
        state: &AppState,
        project: &Value,
        id: &str,
        seed: u64,
        inputs: Option<&JsonObject>,
    ) -> String {
        let project_id = project["id"].as_str().unwrap();
        let root = FsPath::new(project["path"].as_str().unwrap());
        let role = |key| inputs.and_then(|inputs| inputs.get(key));
        let digest = |key| {
            role(key)
                .and_then(|source| source.get("digest"))
                .and_then(Value::as_str)
                .and_then(sha256_digest_from_hex)
        };
        let parent = digest(LTX_CONTINUITY_SOURCE_KEY);
        let scene = digest(LTX_CONTINUITY_SCENE_KEY);
        let end = digest(LTX_CONTINUITY_END_KEY);
        let linked = parent.is_some();
        let metadata = LtxCarryMetadata {
            geometry: LtxCarryGeometry {
                width: 256,
                height: 256,
                frames: 65,
                fps: 24,
            },
            weights: [1; 32],
            start_frame: if linked { 40 } else { 0 },
            tail_frames: 25,
            head_frames: Some(17),
            audio_enabled: true,
            parent,
            end_anchor: end,
            scene_source: scene,
            sampling: LtxCarrySampling {
                seed,
                stage1_steps: 8,
                stage2_steps: 3,
                invocation: [2; 32],
                scene_strength: if scene.is_some() { 0.25 } else { 0.0 },
                solver: "euler".to_owned(),
                overlap: linked.then_some(LtxCarryOverlapSettings {
                    frames: 25,
                    regenerate_frames: 8,
                    audio_hold_frames: 12,
                }),
                end: end.map(|_| LtxCarryEndSettings {
                    frames: 17,
                    audio_hold_frames: 0,
                }),
                scene_anchor_row: scene.map(|_| 4),
                scene_reset: false,
                scene_reference: scene,
            },
        };
        let buffers = metadata
            .value_counts()
            .unwrap()
            .map(|counts| LtxCarryStageBuffers {
                video_tail: vec![0.0; counts[0]],
                video_head: vec![0.0; counts[1]],
                audio_tail: vec![0.0; counts[2]],
                audio_head: vec![0.0; counts[3]],
                scene: vec![0.0; counts[4]].into(),
            });
        let carry = LtxCarryState::new(metadata, buffers).unwrap();
        let path = root.join(ltx_continuity_file_rel(id).unwrap());
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        carry
            .write_to(std::fs::File::create(&path).unwrap())
            .unwrap();
        let digest = hex(&carry.digest());
        let media = format!("assets/videos/set/{id}.mp4");
        std::fs::create_dir_all(root.join(&media).parent().unwrap()).unwrap();
        std::fs::write(root.join(&media), b"fixture movie").unwrap();
        let scene_origin = role(LTX_CONTINUITY_SCENE_KEY)
            .and_then(|source| source.get("sceneOriginAssetId"))
            .and_then(Value::as_str)
            .unwrap_or(id);
        let role_id = |key| role(key).and_then(|source| source.get("assetId"));
        let mut facts = [json!({
            "assetId":id,"type":"video","model":"ltx_2_3","mimeType":"video/mp4","mode":"extend_clip",
            "displayName":id,"createdAt":"2026-12-17T00:00:00Z","mediaPath":media,
            "width":256,"height":256,"encodedFps":24,"encodedFrameCount":65,"hasAudio":true,
            "rawAdapterSettings":{"ltx23Tier":"q8","noAudio":false},
            "ltxContinuity":{
                "version":1,"digest":digest,"sceneOriginAssetId":scene_origin,
                "parentAssetId":role_id(LTX_CONTINUITY_SOURCE_KEY),
                "sceneSourceAssetId":role_id(LTX_CONTINUITY_SCENE_KEY),
                "endAnchorAssetId":role_id(LTX_CONTINUITY_END_KEY),
                "startFrame":carry.metadata().start_frame,"tailFrames":25,"headFrames":17,"windowFrames":65,
                "fps":24,"hasAudio":true,
                "join":linked.then(|| json!({
                    "startFrame":40,"videoJoinFrame":57,"audioJoinFrame":52,
                    "dropPreviousFrames":8,"dropIncomingFrames":17,"netAddedFrames":40,
                    "previousAudioSamples":[0,104000],"incomingAudioSamples":[24000,130000]
                })),
            }
        })];
        stamp_ltx_input_history(inputs.unwrap_or(&JsonObject::new()), &mut facts);
        state
            .project_store
            .persist_generated_asset(project_id, "job", "set", &facts[0])
            .unwrap();
        digest
    }

    #[tokio::test]
    async fn ltx_guide_admission_binds_ordered_project_frame_counts() {
        use sceneworks_core::admission::ltx_guides::ltx_guide_host_bytes_from_payload;

        let temp = tempfile::tempdir().unwrap();
        let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let (_, project) = create_project(app.clone(), "LTX guides").await;
        let (_, foreign) = create_project(app, "Foreign guide").await;
        let project_id = project["id"].as_str().unwrap();
        let save_guide = |project: &Value, id: &str, frames: Option<u32>| {
            let media = format!("assets/videos/set/{id}.mp4");
            let path = FsPath::new(project["path"].as_str().unwrap()).join(&media);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"fixture movie").unwrap();
            state
                .project_store
                .persist_generated_asset(
                    project["id"].as_str().unwrap(),
                    "job",
                    "set",
                    &json!({
                        "assetId":id,"type":"video","mimeType":"video/mp4","displayName":id,
                        "createdAt":"2026-12-17T00:00:00Z","mediaPath":media,
                        "width":1280,"height":704,"encodedFrameCount":frames,
                    }),
                )
                .unwrap();
        };
        save_guide(&project, "known", Some(65));
        save_guide(&project, "legacy", None);
        save_guide(&project, "long", Some(369));
        save_guide(&project, "off-grid", Some(66));
        save_guide(&foreign, "outside", Some(65));

        let mut payload = json!({
            "projectId":project_id,"model":"ltx_2_3","mode":"text_to_video",
            "width":1280,"height":704,"fps":24,"sourceClipAssetIds":["known","legacy"],
            "ltxGuideFrameCounts":[1,1],"advanced":{"videoWindows":{"totalFrames":1027}}
        })
        .as_object()
        .unwrap()
        .clone();
        bind_ltx_guide_frame_counts(&state, Some(project_id), &mut payload)
            .await
            .unwrap();
        assert_eq!(payload[LTX_GUIDE_FRAME_COUNTS_KEY], json!([65, null]));
        assert_eq!(
            ltx_guide_host_bytes_from_payload(1280, 704, 361, &payload).unwrap(),
            1280 * 704 * 6 * (66 + 362)
        );

        for (id, status) in [
            ("outside", StatusCode::NOT_FOUND),
            ("long", StatusCode::BAD_REQUEST),
            ("off-grid", StatusCode::BAD_REQUEST),
        ] {
            payload.insert("sourceClipAssetIds".to_owned(), json!([id]));
            let error = bind_ltx_guide_frame_counts(&state, Some(project_id), &mut payload)
                .await
                .unwrap_err();
            assert_eq!(error.status, status, "{id}: {error:?}");
        }
        payload.insert("sourceClipAssetIds".to_owned(), json!(["known", " "]));
        let error = bind_ltx_guide_frame_counts(&state, Some(project_id), &mut payload)
            .await
            .unwrap_err();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        payload.remove("advanced");
        bind_ltx_guide_frame_counts(&state, Some(project_id), &mut payload)
            .await
            .unwrap();
        assert!(payload[LTX_GUIDE_FRAME_COUNTS_KEY].is_null());
    }

    #[tokio::test]
    async fn ltx_linked_recipe_binds_project_roles_and_keeps_history_private() {
        let temp = tempfile::tempdir().unwrap();
        let (app, state) = create_app_with_state(test_settings(&temp)).unwrap();
        let (_, project) = create_project(app.clone(), "LTX linked provenance").await;
        let (_, foreign) = create_project(app.clone(), "Foreign LTX project").await;
        let project_id = project["id"].as_str().unwrap();
        let motion = save_take(&state, &project, "motion", 1, None);
        let scene = save_take(&state, &project, "scene", 2, None);
        save_take(&state, &project, "end", 3, None);
        save_take(&state, &foreign, "foreign-end", 4, None);
        let payload = json!({
            "projectId":project_id,"model":"ltx_2_3","mode":"extend_clip","prompt":"Keep moving",
            "sourceClipAssetId":"motion","width":256,"height":256,"duration":2.708333,"fps":24,
            "advanced":{"ltxContinuity":{"captureTailFrames":25,"captureHeadFrames":17,
                "overlapFrames":25,"regenerateFrames":8,"audioHoldFrames":12,
                "scene":{"source":"replace","assetId":"scene","strength":0.25},
                "endAnchor":{"assetId":"end","frames":17,"audioHoldFrames":0}
            }}
        });
        let mut foreign_payload = payload.clone();
        foreign_payload["advanced"]["ltxContinuity"]["endAnchor"]["assetId"] = json!("foreign-end");
        assert_eq!(
            bind_ltx_continuity_sources(
                &state,
                Some(project_id),
                foreign_payload.as_object_mut().unwrap(),
                None
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::NOT_FOUND,
        );

        let mut bound = payload.as_object().unwrap().clone();
        bound.insert(
            LTX_CONTINUITY_SOURCE_KEY.to_owned(),
            json!({"digest":"forged"}),
        );
        bind_ltx_continuity_sources(&state, Some(project_id), &mut bound, None)
            .await
            .unwrap();
        assert_eq!(bound[LTX_CONTINUITY_SOURCE_KEY]["digest"], motion);
        assert_eq!(bound[LTX_CONTINUITY_SCENE_KEY]["digest"], scene);
        assert_eq!(bound[LTX_CONTINUITY_END_KEY]["headFrames"], 17);
        save_take(&state, &project, "saved", 5, Some(&bound));

        let (status, item) = request(
            app.clone(),
            "GET",
            &format!("/api/v1/projects/{project_id}/assets/saved"),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{item}");
        assert_eq!(item["ltxContinuity"]["parentAssetId"], "motion");
        assert!(item.pointer("/lineage/ltxInputs").is_none());
        for view in ["full", "summary"] {
            let (status, list) = request(
                app.clone(),
                "GET",
                &format!("/api/v1/projects/{project_id}/assets?view={view}"),
                Value::Null,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{list}");
            let entries = list.as_array().unwrap();
            let saved = entries.iter().find(|asset| asset["id"] == "saved").unwrap();
            assert_eq!(saved["recipe"]["rawAdapterSettings"]["ltx23Tier"], "q8");
            assert_eq!(saved["recipe"]["normalizedSettings"]["noAudio"], false);
            assert!(saved.pointer("/lineage/ltxInputs").is_none());
        }

        let mut recipe = payload.as_object().unwrap().clone();
        recipe.insert("ltxRecipeAssetId".to_owned(), json!("saved"));
        let mut authorized_recipe = recipe.clone();
        bind_ltx_continuity_sources(&state, Some(project_id), &mut authorized_recipe, None)
            .await
            .unwrap();
        let mut unbound_retry = bound.clone();
        unbound_retry.remove(LTX_CONTINUITY_SOURCE_KEY);
        let rejection = bind_ltx_continuity_sources(
            &state,
            Some(project_id),
            &mut bound.clone(),
            Some(&unbound_retry),
        )
        .await
        .unwrap_err();
        assert!(
            rejection.detail.contains("no verified input identity"),
            "{rejection:?}"
        );

        let sequence = format!("/api/v1/projects/{project_id}/assets/saved/ltx-sequence");
        let (status, preview) = request(app.clone(), "GET", &sequence, Value::Null).await;
        assert_eq!(status, StatusCode::OK, "{preview}");
        assert_eq!(preview["plan"]["frameCount"], 105);
        assert_eq!(preview["plan"]["audioSampleCount"], 210_000);
        assert_eq!(preview["plan"]["takes"][0]["assetId"], "motion");
        assert!(preview["plan"]["takes"][0].get("mediaSha256").is_none());
        let (status, export) = request(
            app.clone(),
            "POST",
            &sequence,
            json!({"audioFeatherSamples":240}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{export}");
        assert_eq!(export["type"], "timeline_export");
        assert_eq!(export["payload"]["ltxSequenceTipAssetId"], "saved");
        assert!(export["payload"].get("ltxSequence").is_none());
        let export = state
            .jobs_store
            .get_job(export["id"].as_str().unwrap())
            .unwrap();
        let media =
            FsPath::new(project["path"].as_str().unwrap()).join("assets/videos/set/motion.mp4");
        assert_eq!(
            export.payload["ltxSequence"]["takes"][0]["mediaSha256"],
            sceneworks_core::hashing::sha256_file(&media).unwrap()
        );
        std::fs::write(media, b"replacement movie").unwrap();
        let error =
            crate::h3_sequences::revalidate_linked_export(&state, &export, &JsonObject::new())
                .await
                .unwrap_err();
        assert_eq!(error.status, StatusCode::CONFLICT);
        let new_scene = save_take(&state, &project, "scene", 6, None);
        assert_ne!(new_scene, scene);
        let rejected = bind_ltx_continuity_sources(&state, Some(project_id), &mut recipe, None)
            .await
            .unwrap_err();
        assert!(
            rejected.detail.contains("LTX-2.3 scene changed"),
            "{rejected:?}"
        );
        let mut retry = bound.clone();
        let rejected =
            bind_ltx_continuity_sources(&state, Some(project_id), &mut retry, Some(&bound))
                .await
                .unwrap_err();
        assert!(
            rejected.detail.contains("LTX-2.3 scene changed"),
            "{rejected:?}"
        );
    }
}
