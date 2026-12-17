//! Project metadata for the two-stage LTX-2.3 carry. Actual model and codec identities
//! remain sealed inside the native state.

use std::io::{Read, Seek};

use gen_core::ltx_continuity::{LtxCarryEndSettings, LtxCarryMetadata, LtxCarryOverlapSettings};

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

/// The native envelope begins with an eight-byte, versioned marker and a bounded JSON header.
/// Match the declared geometry and allocation length without materializing latent rows in the API.
pub(crate) fn read_ltx_carry_header(
    file: &mut fs::File,
    attachment: &LtxContinuityAttachment,
    width: u32,
    height: u32,
) -> ProjectStoreResult<LtxCarryMetadata> {
    const MAGIC: &[u8; 8] = b"LTXC23\0\x01";
    const MAX_HEADER_BYTES: usize = 16 * 1024;
    let invalid = || {
        ProjectStoreError::BadRequest(
        "Linked LTX-2.3 state has an invalid native header or length. Render the source again or use ordinary Extend.".to_owned(),
    )
    };
    let read_error = |error: std::io::Error| match error.kind() {
        std::io::ErrorKind::UnexpectedEof => invalid(),
        _ => ProjectStoreError::Io(error),
    };
    let mut magic = [0; 8];
    file.read_exact(&mut magic).map_err(read_error)?;
    if &magic != MAGIC {
        return Err(invalid());
    }
    let mut length = [0; 4];
    file.read_exact(&mut length).map_err(read_error)?;
    let length = u32::from_le_bytes(length) as usize;
    if length == 0 || length > MAX_HEADER_BYTES {
        return Err(invalid());
    }
    let mut header = vec![0; length];
    file.read_exact(&mut header).map_err(read_error)?;
    let metadata: LtxCarryMetadata = serde_json::from_slice(&header).map_err(|_| invalid())?;
    let geometry = metadata.geometry;
    let values = metadata.value_counts().map_err(|_| invalid())?;
    let bytes = values
        .into_iter()
        .flatten()
        .try_fold(0u64, |total, count| total.checked_add(count as u64))
        .and_then(|values| values.checked_mul(4))
        .and_then(|bytes| bytes.checked_add(44 + length as u64))
        .ok_or_else(&invalid)?;
    if (
        geometry.width,
        geometry.height,
        geometry.frames,
        geometry.fps,
    ) != (width, height, attachment.window_frames, attachment.fps)
        || metadata.start_frame != attachment.start_frame
        || metadata.tail_frames != attachment.tail_frames
        || metadata.head_frames != attachment.head_frames
        || metadata.audio_enabled != attachment.has_audio
        || file.metadata()?.len() != bytes
        || serde_json::to_vec(&metadata).map_err(|_| invalid())? != header
    {
        return Err(invalid());
    }
    file.rewind()?;
    Ok(metadata)
}

pub(crate) fn ltx_carry_matches_request(
    metadata: &LtxCarryMetadata,
    settings: &Value,
    input_bindings: &Value,
) -> bool {
    use crate::options::ltx_continuity::{
        LTX_CONTINUITY_END_KEY, LTX_CONTINUITY_SCENE_KEY, LTX_CONTINUITY_SOURCE_KEY,
    };
    let digest = |key: &str| {
        input_bindings
            .get(key)
            .and_then(|source| source.get("digest"))
            .and_then(Value::as_str)
            .and_then(crate::hashing::sha256_digest_from_hex)
    };
    let parent = digest(LTX_CONTINUITY_SOURCE_KEY);
    let scene_selection = settings.pointer("/scene/source").and_then(Value::as_str);
    let scene = match scene_selection {
        Some("reset") => None,
        Some("replace") => digest(LTX_CONTINUITY_SCENE_KEY),
        _ => parent,
    };
    let field = |value: &Value, key| value.get(key).and_then(Value::as_u64).unwrap_or(0) as usize;
    let overlap = settings
        .get("overlapFrames")
        .map(|_| LtxCarryOverlapSettings {
            frames: field(settings, "overlapFrames"),
            regenerate_frames: field(settings, "regenerateFrames"),
            audio_hold_frames: field(settings, "audioHoldFrames"),
        });
    let end = settings.get("endAnchor").map(|anchor| LtxCarryEndSettings {
        frames: field(anchor, "frames"),
        audio_hold_frames: field(anchor, "audioHoldFrames"),
    });
    metadata.parent == parent
        && metadata.end_anchor == digest(LTX_CONTINUITY_END_KEY)
        && metadata.sampling.scene_reference == scene
        && metadata.sampling.scene_reset == (scene_selection == Some("reset"))
        && metadata.sampling.scene_strength
            == settings
                .pointer("/scene/strength")
                .and_then(Value::as_f64)
                .unwrap_or(0.0) as f32
        && metadata.sampling.overlap == overlap
        && metadata.sampling.end == end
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
        let mut file = h3_continuity::open_linked_carry(
            &path,
            &relative,
            &attachment.digest,
            unavailable,
            "LTX-2.3",
        )?;
        let dimension = |key| {
            asset
                .get("file")
                .and_then(|file| file.get(key))
                .and_then(Value::as_u64)
                .and_then(|number| u32::try_from(number).ok())
                .ok_or_else(unavailable)
        };
        read_ltx_carry_header(
            &mut file,
            &attachment,
            dimension("width")?,
            dimension("height")?,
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
        || !numeric("byteSize").is_some_and(|bytes| bytes > 0)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attempt_staging::{
        preflight_carry_staging, promote_asset_write_staged_files, staged_relative_path,
        AttemptStagingError, STAGED_COMPANIONS_KEY, STAGED_MEDIA_PATH_KEY,
    };
    use gen_core::ltx_continuity::{
        LtxCarryGeometry, LtxCarrySampling, LtxCarryStageBuffers, LtxCarryState,
    };

    fn initial_state() -> LtxCarryState {
        let metadata = LtxCarryMetadata {
            geometry: LtxCarryGeometry {
                width: 64,
                height: 64,
                frames: 65,
                fps: 24,
            },
            weights: [1; 32],
            start_frame: 0,
            tail_frames: 25,
            head_frames: Some(17),
            audio_enabled: true,
            parent: None,
            end_anchor: None,
            scene_source: None,
            sampling: LtxCarrySampling {
                seed: 17,
                stage1_steps: 8,
                stage2_steps: 3,
                invocation: [2; 32],
                scene_strength: 0.0,
                solver: "euler".to_owned(),
                overlap: None,
                end: None,
                scene_anchor_row: None,
                scene_reset: false,
                scene_reference: None,
            },
        };
        let stages = metadata
            .value_counts()
            .unwrap()
            .map(|count| LtxCarryStageBuffers {
                video_tail: vec![1.0; count[0]],
                video_head: vec![2.0; count[1]],
                audio_tail: vec![3.0; count[2]],
                audio_head: vec![4.0; count[3]],
                scene: vec![5.0; count[4]].into(),
            });
        LtxCarryState::new(metadata, stages).unwrap()
    }

    #[test]
    fn ltx_carry_promotion_verifies_native_header_then_keeps_private_state() {
        let dir = tempfile::tempdir().unwrap();
        let store = ProjectStore::new(dir.path(), "test");
        let project = store.create_project("LTX carry promotion").unwrap();
        let root = Path::new(&project.path);
        let target = ltx_continuity_file_rel("take").unwrap();
        let stage = staged_relative_path("job", "attempt", &target).unwrap();
        let stage_path = root.join(&stage);
        let media = "assets/videos/set/take.mp4";
        let stage_media = staged_relative_path("job", "attempt", media).unwrap();
        fs::create_dir_all(stage_path.parent().unwrap()).unwrap();
        fs::create_dir_all(root.join(&stage_media).parent().unwrap()).unwrap();
        fs::write(root.join(&stage_media), b"movie fixture").unwrap();
        let state = initial_state();
        let mut encoded = Vec::new();
        state.write_to(&mut encoded).unwrap();
        fs::write(&stage_path, &encoded).unwrap();
        let digest = crate::hashing::hex(&state.digest());
        let mut fact = json!({
            "assetId":"take","model":"ltx_2_3","type":"video","displayName":"Take",
            "createdAt":"2026-12-17T00:00:00Z","width":64,"height":64,"mediaPath":media,
            "encodedFrameCount":65,"encodedFps":24,"hasAudio":true,"byteSize":b"movie fixture".len(),
            STAGED_MEDIA_PATH_KEY:stage_media,
            STAGED_COMPANIONS_KEY:[{"stagedPath":stage,"targetPath":target}],
            LTX_CONTINUITY_ATTACHMENT_KEY:{
                "version":1,"digest":digest,"sceneOriginAssetId":"take","startFrame":0,
                "tailFrames":25,"headFrames":17,"windowFrames":65,"fps":24,"hasAudio":true
            },
            LTX_CONTINUITY_SETTINGS_KEY:{"captureTailFrames":25,"captureHeadFrames":17,"scene":{"source":"inherit","strength":0}},
            LTX_CONTINUITY_INPUTS_KEY:{}
        });
        let valid = fact.clone();
        fact[LTX_CONTINUITY_ATTACHMENT_KEY]["fps"] = json!(25);
        assert!(matches!(
            preflight_carry_staging(root, "job", "attempt", &[fact]),
            Err(AttemptStagingError::InvalidLtxCarry(_))
        ));
        fs::write(&stage_path, &encoded[..encoded.len() - 1]).unwrap();
        assert!(matches!(
            promote_asset_write_staged_files(root, "job", Some("attempt"), &mut valid.clone()),
            Err(AttemptStagingError::InvalidLtxCarry(_))
        ));
        assert!(!root.join(media).exists());
        fs::write(&stage_path, encoded).unwrap();
        preflight_carry_staging(root, "job", "attempt", std::slice::from_ref(&valid)).unwrap();
        let mut promoted = valid;
        promote_asset_write_staged_files(root, "job", Some("attempt"), &mut promoted).unwrap();
        let asset = store
            .persist_generated_asset(&project.id, "job", "set", &promoted)
            .unwrap();
        assert!(asset.pointer("/lineage/ltxInputs").is_none());
        assert_eq!(asset["ltxContinuity"]["digest"], digest);
        assert_eq!(
            asset["recipe"]["normalizedSettings"][LTX_CONTINUITY_ATTACHMENT_KEY],
            promoted[LTX_CONTINUITY_SETTINGS_KEY]
        );
        assert!(store.project_file(&project.id, &target).is_err());
        let (file, attachment, _) = store
            .open_ltx_continuity_with_asset(&project.id, "take")
            .unwrap();
        assert_eq!(
            LtxCarryState::read_from(file).unwrap().digest(),
            state.digest()
        );
        assert_eq!(attachment.head_frames, Some(17));
        assert!(store.open_h3_continuity(&project.id, "take").is_err());
        store.purge_asset(&project.id, "take", true).unwrap();
        assert!(!root.join(target).exists());
    }
}
