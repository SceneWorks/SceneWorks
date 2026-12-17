//! Resolve the three independent LTX-2.3 inputs through owned project video assets.

use super::*;
use sceneworks_core::options::ltx_continuity::{
    ltx_continuity_authored, ltx_continuity_options, LtxContinuitySource, LTX_CONTINUITY_END_KEY,
    LTX_CONTINUITY_SCENE_KEY, LTX_CONTINUITY_SOURCE_KEY,
};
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
        .map(identities);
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
