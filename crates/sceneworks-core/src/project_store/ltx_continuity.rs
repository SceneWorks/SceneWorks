//! Project metadata for the two-stage LTX-2.3 carry. Actual model and codec identities
//! remain sealed inside the native state.

use super::*;

pub const LTX_CONTINUITY_ATTACHMENT_KEY: &str = "ltxContinuity";
pub const LTX_CONTINUITY_SETTINGS_KEY: &str = "ltxContinuitySettings";
pub const LTX_CONTINUITY_INPUTS_KEY: &str = "ltxInputs";

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LtxContinuityAttachment {
    pub version: u32,
    pub digest: String,
    pub scene_origin_asset_id: String,
    pub parent_asset_id: Option<String>,
    pub start_frame: u64,
    pub tail_frames: usize,
    pub head_frames: Option<usize>,
    pub window_frames: usize,
    pub fps: u32,
    pub has_audio: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene_source_asset_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_anchor_asset_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replaces_asset_id: Option<String>,
    pub join: Option<H3ContinuityJoin>,
}

pub fn ltx_continuity_file_rel(asset_id: &str) -> ProjectStoreResult<String> {
    h3_continuity::continuity_file_rel(asset_id, "ltxcarry")
}

impl LtxContinuityAttachment {
    pub(crate) fn parse(value: &Value, asset_id: &str) -> ProjectStoreResult<Self> {
        use gen_core::ltx_continuity::{video_rows, LTX_CARRY_MAX_FRAMES};

        let invalid = || {
            ProjectStoreError::BadRequest(
            "Invalid linked LTX-2.3 state metadata. Render the source again or use ordinary Extend.".to_owned(),
        )
        };
        let attachment: Self = serde_json::from_value(value.clone()).map_err(|_| invalid())?;
        let valid_span = |frames| frames <= attachment.window_frames && video_rows(frames).is_ok();
        if attachment.version != 1
            || crate::hashing::sha256_digest_from_hex(&attachment.digest).is_none()
            || !is_safe_id(&attachment.scene_origin_asset_id)
            || attachment.window_frames > LTX_CARRY_MAX_FRAMES as usize
            || !valid_span(attachment.window_frames)
            || !valid_span(attachment.tail_frames)
            || !attachment.head_frames.is_none_or(valid_span)
            || !(1..=100_000).contains(&attachment.fps)
            || !attachment.start_frame.is_multiple_of(8)
            || [
                &attachment.parent_asset_id,
                &attachment.scene_source_asset_id,
                &attachment.end_anchor_asset_id,
                &attachment.replaces_asset_id,
            ]
            .into_iter()
            .flatten()
            .any(|id| !is_safe_id(id) || id == asset_id)
            || attachment.parent_asset_id.is_some() != attachment.join.is_some()
            || (attachment.parent_asset_id.is_none() && attachment.start_frame != 0)
            || (attachment.parent_asset_id.is_none()
                && attachment.scene_source_asset_id.is_none()
                && attachment.scene_origin_asset_id != asset_id)
        {
            return Err(invalid());
        }
        if let Some(join) = &attachment.join {
            let overlap = join
                .drop_incoming_frames
                .checked_add(join.drop_previous_frames);
            if join.start_frame != attachment.start_frame
                || join
                    .start_frame
                    .checked_add(join.drop_incoming_frames as u64)
                    != Some(join.video_join_frame)
                || overlap.and_then(|n| attachment.window_frames.checked_sub(n))
                    != Some(join.net_added_frames)
                || join.net_added_frames == 0
                || join.audio_join_frame < join.start_frame
                || join.previous_audio_samples.is_none()
                || join.incoming_audio_samples.is_some() != attachment.has_audio
                || (join.previous_silence_samples.unwrap_or(0) > 0
                    && join.previous_audio_samples != Some([0, 0]))
            {
                return Err(invalid());
            }
        }
        Ok(attachment)
    }
}

impl ProjectStore {
    pub(super) fn read_ltx_take(
        &self,
        project_path: &Path,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<(LtxContinuityAttachment, Value)> {
        let asset = self.read_linked_take_asset(project_path, project_id, asset_id, unavailable)?;
        if asset.pointer("/recipe/model").and_then(Value::as_str) != Some("ltx_2_3") {
            return Err(unavailable());
        }
        let value = asset
            .get(LTX_CONTINUITY_ATTACHMENT_KEY)
            .ok_or_else(unavailable)?;
        Ok((LtxContinuityAttachment::parse(value, asset_id)?, asset))
    }

    pub fn get_ltx_take(
        &self,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<(LtxContinuityAttachment, Value)> {
        let (path, _guard) = self.lock_project(project_id)?;
        let (attachment, mut asset) = self.read_ltx_take(&path, project_id, asset_id)?;
        redact_h3_input_bindings(&mut asset);
        Ok((attachment, asset))
    }

    /// Retrieve exact replay commitments from the private, authoritative asset sidecar.
    pub fn ltx_recipe_input_history(
        &self,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<crate::contracts::JsonObject> {
        let (path, _guard) = self.lock_project(project_id)?;
        let (_, asset) = self.read_ltx_take(&path, project_id, asset_id)?;
        asset
            .get("lineage")
            .and_then(|value| value.get(LTX_CONTINUITY_INPUTS_KEY))
            .and_then(Value::as_object)
            .cloned()
            .ok_or_else(|| ProjectStoreError::BadRequest(
                "This LTX-2.3 recipe has no verified input history. Submit a new take with the selected inputs."
                    .to_owned(),
            ))
    }

    pub fn open_ltx_continuity_with_asset(
        &self,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<(fs::File, LtxContinuityAttachment, Value)> {
        let (path, _guard) = self.lock_project(project_id)?;
        let (attachment, mut asset) = self.read_ltx_take(&path, project_id, asset_id)?;
        let relative = ltx_continuity_file_rel(asset_id)?;
        let file = h3_continuity::open_linked_carry(
            &path,
            &relative,
            &attachment.digest,
            unavailable,
            "LTX-2.3",
        )?;
        redact_h3_input_bindings(&mut asset);
        Ok((file, attachment, asset))
    }
}

fn unavailable() -> ProjectStoreError {
    ProjectStoreError::NotFound(
        "Linked LTX-2.3 take is unavailable in this project. Restore the source take, save a new linked take, or use ordinary Extend.".to_owned(),
    )
}

/// Compare the exact native trim report with the committed edit and its immutable motion source.
fn ltx_join(
    source: &crate::options::ltx_continuity::LtxContinuitySource,
    target: &LtxContinuityAttachment,
    overlap_frames: u32,
    regenerate_frames: u32,
    audio_hold_frames: u32,
) -> Option<H3ContinuityJoin> {
    use crate::h3_sequence::LTX_SEQUENCE_AUDIO_HZ;
    use gen_core::ltx_continuity::pcm_boundary;

    let advance = source.window_frames.checked_sub(overlap_frames)?;
    let start = source.start_frame.checked_add(u64::from(advance))?;
    let hold = overlap_frames.checked_sub(regenerate_frames)?;
    let video_join_frame = start.checked_add(u64::from(hold))?;
    let audio_join_frame = start.checked_add(u64::from(audio_hold_frames))?;
    let end = start.checked_add(target.window_frames as u64)?;
    let sample = |frame| pcm_boundary(frame, target.fps, LTX_SEQUENCE_AUDIO_HZ).ok();
    let audio_cut = sample(audio_join_frame)?;
    let previous_samples = audio_cut.checked_sub(sample(source.start_frame)?)?;
    let incoming_start = audio_cut.checked_sub(sample(start)?)?;
    let incoming_end = sample(end)?.checked_sub(sample(start)?)?;
    Some(H3ContinuityJoin {
        start_frame: start,
        video_join_frame,
        audio_join_frame,
        drop_previous_frames: regenerate_frames as usize,
        drop_incoming_frames: hold as usize,
        net_added_frames: target.window_frames.checked_sub(overlap_frames as usize)?,
        previous_audio_samples: Some([
            0,
            if source.has_audio {
                previous_samples
            } else {
                0
            },
        ]),
        previous_silence_samples: (!source.has_audio && previous_samples > 0)
            .then_some(previous_samples),
        incoming_audio_samples: target.has_audio.then_some([incoming_start, incoming_end]),
    })
}

/// Accept only the attachment that the authorized LTX-2.3 request could have produced.
pub(crate) fn validate_ltx_continuity_result(
    job: &crate::contracts::JobSnapshot,
    status: &crate::contracts::JobStatus,
    result: Option<&crate::contracts::JsonObject>,
) -> Result<(), String> {
    use crate::contracts::JobStatus;
    use crate::options::ltx_continuity::{
        ltx_continuity_authored, ltx_continuity_options, LtxContinuitySource,
        LtxSceneSourceOptions, LTX_CONTINUITY_END_KEY, LTX_CONTINUITY_SCENE_KEY,
        LTX_CONTINUITY_SOURCE_KEY,
    };
    use crate::video_request::VideoRequest;

    let writes = result
        .and_then(|result| result.get("assetWrites"))
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    if status != &JobStatus::Completed || !ltx_continuity_authored(&job.payload) {
        if writes.iter().any(|fact| {
            [LTX_CONTINUITY_ATTACHMENT_KEY, LTX_CONTINUITY_SETTINGS_KEY]
                .into_iter()
                .any(|key| fact.get(key).is_some())
        }) {
            return Err(
                "Linked LTX-2.3 state requires a completed render that requested capture."
                    .to_owned(),
            );
        }
        return Ok(());
    }
    if crate::request_validation::kind_for_job(&job.job_type) != Some("video") {
        return Err("Linked LTX-2.3 state requires a video job.".to_owned());
    }
    let invalid =
        || "The linked LTX-2.3 movie does not match its authorized inputs or timeline.".to_owned();
    let [fact] = writes else {
        return Err(invalid());
    };
    let asset_id = fact
        .get("assetId")
        .and_then(Value::as_str)
        .ok_or_else(&invalid)?;
    let set_id = result
        .and_then(|result| result.get("generationSetId"))
        .and_then(Value::as_str)
        .ok_or_else(&invalid)?;
    super::media::generated_movie_path(fact, set_id).map_err(|error| error.to_string())?;
    let attachment = LtxContinuityAttachment::parse(
        fact.get(LTX_CONTINUITY_ATTACHMENT_KEY)
            .ok_or_else(&invalid)?,
        asset_id,
    )
    .map_err(|error| error.to_string())?;
    let request = VideoRequest::from_payload(&job.payload);
    let frames = request.frame_count();
    let options =
        ltx_continuity_options(&job.payload, &request.model, &request.mode, Some(frames))?
            .ok_or_else(&invalid)?;
    let frozen = |key: &str| -> Result<Option<LtxContinuitySource>, String> {
        job.payload
            .get(key)
            .filter(|value| !value.is_null())
            .map(|value| {
                let source: LtxContinuitySource =
                    serde_json::from_value(value.clone()).map_err(|_| invalid())?;
                if job.project_id.as_deref() != Some(source.project_id.as_str())
                    || (source.width, source.height, source.fps)
                        != (request.width, request.height, options.fps)
                {
                    return Err(invalid());
                }
                Ok(source)
            })
            .transpose()
    };
    let parent = frozen(LTX_CONTINUITY_SOURCE_KEY)?;
    let scene = frozen(LTX_CONTINUITY_SCENE_KEY)?;
    let end = frozen(LTX_CONTINUITY_END_KEY)?;
    let identify =
        |source: Option<&LtxContinuitySource>| source.map(|source| source.asset_id.clone());
    let compare_id = |source: Option<&LtxContinuitySource>, expected: Option<&str>| {
        source.map(|source| source.asset_id.as_str()) == expected
    };
    if !compare_id(
        parent.as_ref(),
        options.overlap.and(request.source_clip_asset_id.as_deref()),
    ) || !compare_id(scene.as_ref(), options.scene.asset_id.as_deref())
        || !compare_id(
            end.as_ref(),
            options
                .end_anchor
                .as_ref()
                .map(|anchor| anchor.asset_id.as_str()),
        )
    {
        return Err(invalid());
    }
    let join = match (options.overlap, parent.as_ref()) {
        (None, None) => None,
        (Some(overlap), Some(source)) => Some(
            ltx_join(
                source,
                &attachment,
                overlap.overlap_frames,
                overlap.regenerate_frames,
                overlap.audio_hold_frames,
            )
            .ok_or_else(&invalid)?,
        ),
        _ => return Err(invalid()),
    };
    let scene_owner = match options.scene.source {
        LtxSceneSourceOptions::Inherit => parent.as_ref(),
        LtxSceneSourceOptions::Replace => scene.as_ref(),
        LtxSceneSourceOptions::Reset => None,
    };
    let scene_origin = if let Some(source) = scene_owner {
        source
            .scene_origin_asset_id
            .as_deref()
            .ok_or_else(&invalid)?
    } else {
        asset_id
    };
    let settings = serde_json::to_value(&options).map_err(|error| error.to_string())?;
    let numeric = |key| fact.get(key).and_then(Value::as_u64);
    if fact.get("type").and_then(Value::as_str) != Some("video")
        || fact.get("model").and_then(Value::as_str) != Some(request.model.as_str())
        || numeric("width") != Some(u64::from(request.width))
        || numeric("height") != Some(u64::from(request.height))
        || numeric("encodedFrameCount") != Some(u64::from(frames))
        || fact.get("encodedFps").and_then(Value::as_f64) != Some(f64::from(options.fps))
        || fact.get("hasAudio").and_then(Value::as_bool) != Some(options.audio_enabled)
        || fact.get(LTX_CONTINUITY_SETTINGS_KEY) != Some(&settings)
        || attachment.window_frames != frames as usize
        || attachment.fps != options.fps
        || attachment.has_audio != options.audio_enabled
        || attachment.tail_frames != options.capture_tail_frames as usize
        || attachment.head_frames != options.capture_head_frames.map(|frames| frames as usize)
        || attachment.join != join
        || attachment.scene_origin_asset_id != scene_origin
        || attachment.parent_asset_id != identify(parent.as_ref())
        || attachment.scene_source_asset_id != identify(scene.as_ref())
        || attachment.end_anchor_asset_id != identify(end.as_ref())
        || attachment.replaces_asset_id != options.replaces_asset_id
    {
        return Err(invalid());
    }
    Ok(())
}
