//! Private, immutable H3 carry attached to a project video. Each state contains the inherited
//! scene latent, so deleting an ancestor never removes data used by a surviving take.

use std::io::{Seek, SeekFrom};

use super::*;

pub const H3_CONTINUITY_ATTACHMENT_KEY: &str = "h3Continuity";
pub const H3_CONTINUITY_SETTINGS_KEY: &str = "h3ContinuitySettings";
/// Sidecar-only replay commitments. Public lineage keeps the role asset IDs and the join.
pub const H3_CONTINUITY_INPUTS_KEY: &str = "h3Inputs";

pub(crate) fn redact_h3_input_bindings(asset: &mut Value) {
    if let Some(lineage) = asset.get_mut("lineage").and_then(Value::as_object_mut) {
        lineage.remove(H3_CONTINUITY_INPUTS_KEY);
    }
}

const H3_CONTINUITY_DIR: &str = "assets/videos/continuity";

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct H3ContinuityAttachment {
    pub version: u32,
    pub digest: String,
    pub scene_origin_asset_id: String,
    pub parent_asset_id: Option<String>,
    pub tail_frames: usize,
    pub head_frames: Option<usize>,
    pub window_frames: usize,
    pub has_audio: bool,
    #[serde(default)]
    pub has_scene_tail: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene_source_asset_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_anchor_asset_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replaces_asset_id: Option<String>,
    pub join: Option<H3ContinuityJoin>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct H3ContinuityJoin {
    pub start_frame: u64,
    pub video_join_frame: u64,
    pub audio_join_frame: u64,
    pub drop_previous_frames: usize,
    pub drop_incoming_frames: usize,
    pub net_added_frames: usize,
    pub previous_audio_samples: Option<[u64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_silence_samples: Option<u64>,
    pub incoming_audio_samples: Option<[u64; 2]>,
}

pub fn h3_continuity_file_rel(asset_id: &str) -> ProjectStoreResult<String> {
    if !is_safe_id(asset_id) {
        return Err(ProjectStoreError::BadRequest(
            "Invalid video asset id".to_owned(),
        ));
    }
    Ok(format!("{H3_CONTINUITY_DIR}/{asset_id}.h3carry"))
}

pub(crate) fn is_h3_continuity_path(relative: &str) -> bool {
    let mut parts = relative
        .split('/')
        .filter(|part| !matches!(*part, "" | "."));
    ["assets", "videos", "continuity"].iter().all(|part| {
        parts.next().is_some_and(|value| {
            value
                .trim_end_matches(['.', ' '])
                .eq_ignore_ascii_case(part)
        })
    })
}

/// Resolve this private directory without permitting links to another project footprint.
pub(crate) fn confine_h3_continuity_file(root: &Path, relative: &str) -> std::io::Result<PathBuf> {
    super::confined_deletion_target(root, relative, "Linked H3 state").map_err(
        |error| match error {
            ProjectStoreError::Io(error) => error,
            other => std::io::Error::new(std::io::ErrorKind::InvalidInput, other),
        },
    )
}

impl H3ContinuityAttachment {
    /// Legacy initial takes can supply their last motion plane as the scene tail. A v1 take
    /// with an end hold has another take's plane there and must use a deliberate scene reset to
    /// capture a clean tail. v2 retains the original scene tail independently of motion.
    pub fn scene_tail_available(&self) -> bool {
        if self.version == 1 {
            self.parent_asset_id.is_none()
                && self.scene_source_asset_id.is_none()
                && self.end_anchor_asset_id.is_none()
        } else {
            self.has_scene_tail
        }
    }

    /// A v1 end-held initial window has never saved a clean scene tail. Using it as a
    /// replacement scene would promote the held end plane into the native v2 lineage.
    pub fn legacy_end_held_scene(&self) -> bool {
        self.version == 1 && self.parent_asset_id.is_none() && self.end_anchor_asset_id.is_some()
    }

    pub(crate) fn parse(value: &Value, asset_id: &str) -> ProjectStoreResult<Self> {
        let invalid =
            || ProjectStoreError::BadRequest("Invalid linked H3 state metadata".to_owned());
        let attachment: Self = serde_json::from_value(value.clone()).map_err(|_| invalid())?;
        let valid_span = |frames: usize| {
            frames <= attachment.window_frames
                && (frames == 1 || (frames >= 5 && (frames - 5).is_multiple_of(17)))
        };
        if !matches!(attachment.version, 1 | 2)
            || attachment.digest.len() != 64
            || !attachment
                .digest
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
            || !is_safe_id(&attachment.scene_origin_asset_id)
            || !u32::try_from(attachment.window_frames)
                .ok()
                .is_some_and(|frames| {
                    crate::video_request::MINIMAX_H3_LEGAL_FRAME_COUNTS.contains(&frames)
                })
            || !valid_span(attachment.tail_frames)
            || !attachment.head_frames.is_none_or(valid_span)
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
            if join
                .start_frame
                .checked_add(join.drop_incoming_frames as u64)
                != Some(join.video_join_frame)
                || overlap.and_then(|frames| attachment.window_frames.checked_sub(frames))
                    != Some(join.net_added_frames)
                || join.net_added_frames == 0
                || join.previous_audio_samples.is_some() != attachment.has_audio
                || join.incoming_audio_samples.is_some() != attachment.has_audio
                || (join.previous_silence_samples.is_some()
                    && join.previous_audio_samples != Some([0, 0]))
            {
                return Err(invalid());
            }
        }
        Ok(attachment)
    }
}

impl ProjectStore {
    pub(super) fn read_h3_take(
        &self,
        project_path: &Path,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<(H3ContinuityAttachment, Value)> {
        let sidecar =
            self.find_asset_sidecar(project_path, asset_id)
                .map_err(|error| match error {
                    ProjectStoreError::NotFound(_) => unavailable_h3_take(),
                    other => other,
                })?;
        let sidecar_relative = relative_string(project_path, &sidecar)?;
        let sidecar =
            super::confined_deletion_target(project_path, &sidecar_relative, "Video sidecar")
                .map_err(|_| unavailable_h3_take())?;
        let asset = read_json(&sidecar)?;
        if asset.get("id").and_then(Value::as_str) != Some(asset_id)
            || asset.get("projectId").and_then(Value::as_str) != Some(project_id)
            || asset.get("type").and_then(Value::as_str) != Some("video")
            || asset.pointer("/status/trashed").and_then(Value::as_bool) == Some(true)
        {
            return Err(unavailable_h3_take());
        }
        let attachment = H3ContinuityAttachment::parse(
            asset.get(H3_CONTINUITY_ATTACHMENT_KEY).ok_or_else(unavailable_h3_take)?,
            asset_id,
        ).map_err(|_| ProjectStoreError::BadRequest(
            "Linked H3 state has incompatible metadata. Render the source again or use ordinary Extend.".to_owned(),
        ))?;
        Ok((attachment, asset))
    }

    /// Resolve authoring and replay provenance without opening the take's latents.
    pub fn get_h3_take(
        &self,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<(H3ContinuityAttachment, Value)> {
        let (project_path, _project_guard) = self.lock_project(project_id)?;
        let (attachment, mut asset) = self.read_h3_take(&project_path, project_id, asset_id)?;
        redact_h3_input_bindings(&mut asset);
        Ok((attachment, asset))
    }

    /// Internal replay lookup. The sidecar remains authoritative after the originating job has
    /// been pruned. The job ID is the fallback for takes recorded by earlier builds.
    pub fn h3_recipe_input_history(
        &self,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<(Option<crate::contracts::JsonObject>, Option<String>)> {
        let (project_path, _project_guard) = self.lock_project(project_id)?;
        let (_, asset) = self.read_h3_take(&project_path, project_id, asset_id)?;
        let lineage = asset.get("lineage");
        let bindings = lineage
            .and_then(|lineage| lineage.get(H3_CONTINUITY_INPUTS_KEY))
            .and_then(Value::as_object)
            .cloned();
        let job_id = lineage
            .and_then(|lineage| lineage.get("jobId"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        Ok((bindings, job_id))
    }

    /// Open state through a live project-owned video asset. Never accept a path from a caller or
    /// a sidecar. The file handle remains owned by the reader after releasing the project lock.
    /// The native reader verifies the state checksum and its digest before using any latent rows.
    pub fn open_h3_continuity(
        &self,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<(fs::File, H3ContinuityAttachment)> {
        let (file, attachment, _) = self.open_h3_continuity_with_asset(project_id, asset_id)?;
        Ok((file, attachment))
    }

    pub fn open_h3_continuity_with_asset(
        &self,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<(fs::File, H3ContinuityAttachment, Value)> {
        let (project_path, _project_guard) = self.lock_project(project_id)?;
        let relative = h3_continuity_file_rel(asset_id)?;
        let (attachment, mut asset) = self.read_h3_take(&project_path, project_id, asset_id)?;
        let path = confine_h3_continuity_file(&project_path, &relative)
            .map_err(|_| unavailable_h3_take())?;
        if !fs::symlink_metadata(&path).is_ok_and(|meta| meta.is_file()) {
            return Err(unavailable_h3_take());
        }
        let mut file = fs::File::open(path).map_err(|error| match error.kind() {
            std::io::ErrorKind::NotFound => unavailable_h3_take(),
            _ => ProjectStoreError::Io(error),
        })?;
        // A cheap trailer check rejects a truncated or substituted file at enqueue. Reading all
        // rows here would charge the request path twice. The native reader checks every byte once
        // the worker has admitted the file's memory cost.
        let corrupt = || {
            ProjectStoreError::BadRequest(
                "Linked H3 state is corrupt. Render the source again or use ordinary Extend."
                    .to_owned(),
            )
        };
        let mut trailer = [0; 32];
        let stamp = file.metadata()?;
        if !stamp.is_file() || stamp.len() <= trailer.len() as u64 {
            return Err(corrupt());
        }
        file.seek(SeekFrom::End(-(trailer.len() as i64)))?;
        file.read_exact(&mut trailer).map_err(|_| corrupt())?;
        if crate::hashing::sha256_digest_from_hex(&attachment.digest) != Some(trailer) {
            return Err(corrupt());
        }
        file.rewind()?;
        redact_h3_input_bindings(&mut asset);
        Ok((file, attachment, asset))
    }
}

fn unavailable_h3_take() -> ProjectStoreError {
    ProjectStoreError::NotFound(
        "Linked H3 take is unavailable in this project. Restore the source take or render it with linked continuity enabled. You can also use ordinary Extend."
            .to_owned(),
    )
}

fn linked_take_media(fact: &Value, set_id: &str) -> ProjectStoreResult<String> {
    let invalid = || ProjectStoreError::BadRequest("Invalid linked H3 output path".to_owned());
    let media = fact
        .get("mediaPath")
        .and_then(Value::as_str)
        .ok_or_else(&invalid)?;
    let [assets, videos, directory, file] = media.split('/').collect::<Vec<_>>()[..] else {
        return Err(invalid());
    };
    if assets != "assets"
        || videos != "videos"
        || directory != set_id
        || !is_safe_id(set_id)
        || !file.ends_with(".mp4")
        || crate::safe_path::portable_relative_path_parts(media).is_err()
    {
        return Err(invalid());
    }
    Ok(media.to_owned())
}

impl ProjectStore {
    /// Reclaim an accepted attempt's files when its mandatory carry cannot be recovered. The
    /// winner's generation-set path and asset ID own this footprint, even before indexing.
    pub fn discard_unpublished_h3_take(
        &self,
        project_id: &str,
        job_id: &str,
        attempt_id: &str,
        set_id: &str,
        fact: &Value,
    ) -> ProjectStoreResult<()> {
        use crate::attempt_staging::{
            cleanup_attempt_staging, staged_relative_path, AttemptStagingError,
        };
        let (root, _guard) = self.lock_project(project_id)?;
        let media = linked_take_media(fact, set_id)?;
        let asset_id = fact.get("assetId").and_then(Value::as_str).ok_or_else(|| {
            ProjectStoreError::BadRequest("Linked H3 output has no asset ID".to_owned())
        })?;
        let state = h3_continuity_file_rel(asset_id)?;
        let sidecar = self.get_asset(project_id, asset_id);
        match sidecar {
            Ok(asset)
                if asset.pointer("/lineage/jobId").and_then(Value::as_str) == Some(job_id)
                    && asset.get("generationSetId").and_then(Value::as_str) == Some(set_id) =>
            {
                self.purge_asset(project_id, asset_id, true)?;
            }
            Ok(_) => {
                return Err(ProjectStoreError::Conflict(
                    "Linked H3 asset belongs to another job".to_owned(),
                ))
            }
            Err(ProjectStoreError::NotFound(_)) => {}
            Err(error) => return Err(error),
        }
        let poster = Path::new(&media)
            .with_extension("poster.jpg")
            .to_string_lossy()
            .replace('\\', "/");
        for relative in [media, poster, state] {
            let staged = staged_relative_path(job_id, attempt_id, &relative)
                .map_err(|error| ProjectStoreError::BadRequest(error.to_string()))?;
            // If the staged file remains, the corresponding destination may belong to an
            // unrelated older asset. In particular, leave pre-existing carry conflicts alone.
            match confine_h3_continuity_file(&root, &staged) {
                Ok(path) if path.is_file() => continue,
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::InvalidInput => {
                    tracing::warn!(
                        job_id,
                        "Refused to remove output from an aliased H3 staging path"
                    );
                    continue;
                }
                Err(error) => return Err(error.into()),
            }
            match confine_h3_continuity_file(&root, &relative) {
                Ok(path) if path.is_file() => fs::remove_file(path)?,
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::InvalidInput => {
                    tracing::warn!(job_id, "Refused to remove an aliased H3 output");
                }
                Err(error) => return Err(error.into()),
            }
        }
        match cleanup_attempt_staging(&root, job_id, attempt_id) {
            Ok(_) => Ok(()),
            Err(AttemptStagingError::InvalidPath(error)) => {
                tracing::warn!(job_id, %error, "Refused to remove an aliased H3 attempt directory");
                Ok(())
            }
            Err(AttemptStagingError::Io(error)) => Err(error.into()),
            Err(error) => Err(ProjectStoreError::BadRequest(error.to_string())),
        }
    }
}

/// Bind the attachment to the durable request before JobsStore accepts terminal ownership.
/// File publication happens later, through the normal attempt recovery path.
pub(crate) fn validate_h3_continuity_result(
    job: &crate::contracts::JobSnapshot,
    status: &crate::contracts::JobStatus,
    result: Option<&crate::contracts::JsonObject>,
) -> Result<(), String> {
    use crate::contracts::JobStatus;
    use crate::video_request::VideoRequest;
    use sceneworks_options::h3_continuity::{
        h3_continuity_authored, h3_continuity_options, H3SceneSelection, H3_CONTINUITY_SCENE_KEY,
        H3_CONTINUITY_SOURCE_KEY,
    };

    let writes = result
        .and_then(|result| result.get("assetWrites"))
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let is_video = crate::request_validation::kind_for_job(&job.job_type) == Some("video");
    let capturing =
        is_video && h3_continuity_authored(&job.payload) && status == &JobStatus::Completed;
    if !capturing {
        if writes
            .iter()
            .any(|fact| fact.get(H3_CONTINUITY_ATTACHMENT_KEY).is_some())
        {
            return Err(
                "Linked H3 state requires a successful video job that requested capture".to_owned(),
            );
        }
        return Ok(());
    }
    let missing = || "Linked H3 render did not report its requested continuation state".to_owned();
    let [fact] = writes else {
        return Err(missing());
    };
    let set_id = result
        .and_then(|result| result.get("generationSetId"))
        .and_then(Value::as_str)
        .ok_or_else(&missing)?;
    linked_take_media(fact, set_id).map_err(|error| error.to_string())?;
    let asset_id = fact
        .get("assetId")
        .and_then(Value::as_str)
        .ok_or_else(&missing)?;
    let attachment = H3ContinuityAttachment::parse(
        fact.get(H3_CONTINUITY_ATTACHMENT_KEY)
            .ok_or_else(&missing)?,
        asset_id,
    )
    .map_err(|error| error.to_string())?;
    let request = VideoRequest::from_payload(&job.payload);
    let frames = request.frame_count();
    let options = h3_continuity_options(&job.payload, &request.model, &request.mode, Some(frames))?
        .ok_or_else(&missing)?;
    let expected_settings = serde_json::to_value(&options).map_err(|error| error.to_string())?;
    let matches_parent = match (options.overlap, &attachment.join) {
        (Some(overlap), Some(join)) => {
            request.source_clip_asset_id == attachment.parent_asset_id
                && join.drop_previous_frames == overlap.regenerate_frames as usize
                && join.drop_incoming_frames == overlap.retained_frames() as usize
                && join
                    .start_frame
                    .checked_add(u64::from(overlap.audio_hold_frames))
                    == Some(join.audio_join_frame)
        }
        (None, None) => attachment.parent_asset_id.is_none(),
        _ => false,
    };
    let selected_scene = options
        .protection
        .as_ref()
        .and_then(|settings| settings.scene_asset_id.as_deref());
    let scene_selection = options
        .protection
        .as_ref()
        .map_or(H3SceneSelection::Inherit, |settings| settings.scene);
    let input_origin = |key: &str| {
        job.payload
            .get(key)
            .and_then(|snapshot| snapshot.get("sceneOriginAssetId"))
            .and_then(Value::as_str)
    };
    let scene_origin = match scene_selection {
        H3SceneSelection::Inherit if options.overlap.is_some() => {
            input_origin(H3_CONTINUITY_SOURCE_KEY)
        }
        H3SceneSelection::Replace => input_origin(H3_CONTINUITY_SCENE_KEY),
        H3SceneSelection::Inherit | H3SceneSelection::Reset => Some(asset_id),
    };
    let matches_lineage = scene_origin
        .is_none_or(|origin| origin == attachment.scene_origin_asset_id)
        && selected_scene == attachment.scene_source_asset_id.as_deref()
        && options
            .end_anchor
            .as_ref()
            .map(|anchor| anchor.asset_id.as_str())
            == attachment.end_anchor_asset_id.as_deref()
        && options.replaces_asset_id == attachment.replaces_asset_id
        && options.capture_head_frames.map(|frames| frames as usize) == attachment.head_frames;
    if job.project_id.is_none()
        || attachment.window_frames != frames as usize
        || attachment.tail_frames != options.capture_tail_frames as usize
        || fact.get("model").and_then(Value::as_str) != Some(request.model.as_str())
        || fact.get("encodedFrameCount").and_then(Value::as_u64) != Some(u64::from(frames))
        || !attachment.has_audio
        || fact.get("hasAudio").and_then(Value::as_bool) != Some(attachment.has_audio)
        || fact.get(H3_CONTINUITY_SETTINGS_KEY) != Some(&expected_settings)
        || !matches_parent
        || !matches_lineage
    {
        return Err(
            "Published linked H3 state does not match the admitted video request".to_owned(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attempt_staging::{
        promote_asset_write_staged_files, staged_relative_path, validate_asset_writes_staging,
    };
    use gen_core::{
        h3_continuity::{
            H3CarryBuffers, H3CarryGeometry, H3CarryMetadata, H3CarrySampling, H3CarryState,
        },
        H3Checkpoint,
    };

    fn state(parent: Option<[u8; 32]>, start_frame: u64) -> H3CarryState {
        H3CarryState::new(
            H3CarryMetadata {
                geometry: H3CarryGeometry {
                    width: 32,
                    height: 32,
                    frames: 124,
                    video_rows_per_latent: 1,
                    video_features: 1,
                    audio_channels: 0,
                    audio_features: 0,
                },
                checkpoint: H3Checkpoint::Base,
                weights: [1; 32],
                start_frame,
                tail_frames: 22,
                head_frames: None,
                parent,
                end_anchor: None,
                invocation: [2; 32],
                scene: None,
                sampling: H3CarrySampling {
                    seed: 123,
                    steps: 1,
                    guidance: 1.0,
                    shift: 1.0,
                },
            },
            H3CarryBuffers {
                origin: std::sync::Arc::new(vec![0.5]),
                video_tail: vec![0.25; 7],
                audio_tail: None,
                video_head: None,
                audio_head: None,
                scene_tail: None,
            },
        )
        .unwrap()
    }

    fn staged_take(project: &Path, id: &str, parent: Option<&str>, state: &H3CarryState) -> Value {
        let media = format!("assets/videos/output/{id}.mp4");
        let companion = h3_continuity_file_rel(id).unwrap();
        let stage = |target: &str| staged_relative_path("job", "attempt", target).unwrap();
        let staged_media = project.join(stage(&media));
        let staged_state = project.join(stage(&companion));
        fs::create_dir_all(staged_media.parent().unwrap()).unwrap();
        fs::create_dir_all(staged_state.parent().unwrap()).unwrap();
        fs::write(staged_media, b"fixture media").unwrap();
        state
            .write_to(fs::File::create(staged_state).unwrap())
            .unwrap();
        let settings = match parent {
            Some(_) => {
                json!({"captureTailFrames": 22, "overlapFrames": 22, "regenerateFrames":17, "audioHoldFrames":0})
            }
            None => json!({"captureTailFrames":22}),
        };
        json!({
            "assetId": id, "type": "video", "mimeType": "video/mp4", "model": "minimax_h3",
            "displayName": id, "createdAt": "2026-12-16T20:00:00Z",
            "mediaPath": media, "stagedMediaPath": stage(&media),
            "stagedCompanions": [{"stagedPath": stage(&companion), "targetPath": companion}],
            "sourceClipAssetId": parent,
            "h3ContinuitySettings": settings,
            "h3Continuity": H3ContinuityAttachment {
                version: 1,
                digest: crate::hashing::hex(&state.digest()),
                scene_origin_asset_id: parent.unwrap_or(id).to_owned(),
                parent_asset_id: parent.map(str::to_owned),
                tail_frames: 22,
                window_frames: 124,
                head_frames: None,
                has_audio: false,
                has_scene_tail: false,
                scene_source_asset_id: None,
                end_anchor_asset_id: None,
                replaces_asset_id: None,
                join: parent.map(|_| H3ContinuityJoin {
                    start_frame: 102,
                    video_join_frame: 107,
                    audio_join_frame: 102,
                    drop_previous_frames: 17,
                    drop_incoming_frames: 5,
                    net_added_frames: 102,
                    previous_audio_samples: None,
                    previous_silence_samples: None,
                    incoming_audio_samples: None,
                }),
            },
        })
    }

    #[test]
    fn linked_h3_publication_recovers_and_purge_keeps_descendant_state() {
        let temp = tempfile::tempdir().unwrap();
        let data = temp.path().join("data");
        let store = ProjectStore::new(&data, "test");
        let project = store.create_project("Linked renders").unwrap();
        let foreign = store.create_project("Other project").unwrap();
        let root = Path::new(&project.path);
        let origin = state(None, 0);
        let child = state(Some(origin.digest()), 102);
        for (id, parent, native) in [("origin", None, &origin), ("child", Some("origin"), &child)] {
            let fact = staged_take(root, id, parent, native);
            let mut promoted = fact.clone();
            promote_asset_write_staged_files(root, "job", Some("attempt"), &mut promoted).unwrap();
            // Recovery receives the original terminal report after files have already moved.
            let mut recovered = fact;
            promote_asset_write_staged_files(root, "job", Some("attempt"), &mut recovered).unwrap();
            assert_eq!(promoted, recovered);
            let asset = store
                .persist_generated_asset(&project.id, "job", "set", &recovered)
                .unwrap();
            assert_eq!(
                asset["recipe"]["normalizedSettings"]["h3Continuity"],
                recovered["h3ContinuitySettings"]
            );
            assert!(asset.get("stagedCompanions").is_none());
        }
        drop(store);
        let store = ProjectStore::new(&data, "test");
        let (file, attachment) = store.open_h3_continuity(&project.id, "child").unwrap();
        assert_eq!(
            H3CarryState::read_from(file).unwrap().digest(),
            child.digest()
        );
        assert_eq!(attachment.scene_origin_asset_id, "origin");
        assert!(store.open_h3_continuity(&foreign.id, "child").is_err());
        assert!(store.open_h3_continuity(&project.id, "../child").is_err());
        let source_rel = h3_continuity_file_rel("origin").unwrap();
        assert!(store.project_file(&project.id, &source_rel).is_err());
        store.delete_asset(&project.id, "origin").unwrap();
        assert!(
            root.join(&source_rel).is_file(),
            "discard keeps restorable state"
        );
        assert!(store.open_h3_continuity(&project.id, "origin").is_err());
        store
            .update_asset_status(
                &project.id,
                "origin",
                AssetStatusPatch {
                    trashed: Some(false),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(store.open_h3_continuity(&project.id, "origin").is_ok());
        store.purge_asset(&project.id, "origin", true).unwrap();
        assert!(!root.join(source_rel).exists());
        assert!(store.open_h3_continuity(&project.id, "child").is_ok());

        let saved = root.join(h3_continuity_file_rel("child").unwrap());
        let mut bytes = fs::read(&saved).unwrap();
        // The header and trailer are unchanged. Native loading still checks the body.
        let last_value = bytes.len() - 36;
        bytes[last_value] ^= 1;
        fs::write(&saved, &bytes).unwrap();
        let (file, _) = store.open_h3_continuity(&project.id, "child").unwrap();
        assert!(H3CarryState::read_from(file).is_err());
        bytes.pop();
        fs::write(&saved, bytes).unwrap();
        let error = store.open_h3_continuity(&project.id, "child").unwrap_err();
        assert!(error.to_string().contains("corrupt"));
        assert!(error.to_string().contains("ordinary Extend"));

        fs::remove_file(saved).unwrap();
        let error = store.open_h3_continuity(&project.id, "child").unwrap_err();
        assert!(error.to_string().contains("ordinary Extend"));
    }

    #[test]
    fn linked_h3_companion_refuses_wrong_asset_and_corruption_before_promotion() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let fact = staged_take(root, "origin", None, &state(None, 0));
        let mut wrong_owner = fact.clone();
        wrong_owner["assetId"] = json!("unrelated");
        wrong_owner["h3Continuity"]["sceneOriginAssetId"] = json!("unrelated");
        assert!(validate_asset_writes_staging(&[wrong_owner], "job", Some("attempt")).is_err());
        assert!(validate_asset_writes_staging(
            std::slice::from_ref(&fact),
            "job",
            Some("other_attempt")
        )
        .is_err());

        let path = root.join(fact["stagedCompanions"][0]["stagedPath"].as_str().unwrap());
        let mut corrupt = fs::read(&path).unwrap();
        corrupt[20] ^= 1;
        fs::write(&path, corrupt).unwrap();
        let mut rejected = fact.clone();
        assert!(
            promote_asset_write_staged_files(root, "job", Some("attempt"), &mut rejected).is_err()
        );
        assert!(!root.join(fact["mediaPath"].as_str().unwrap()).exists());
        assert!(!root
            .join(h3_continuity_file_rel("origin").unwrap())
            .exists());

        #[cfg(unix)]
        {
            let linked = path.with_extension("other");
            fs::rename(&path, &linked).unwrap();
            std::os::unix::fs::symlink(&linked, &path).unwrap();
            assert!(
                promote_asset_write_staged_files(root, "job", Some("attempt"), &mut rejected)
                    .is_err()
            );
            assert!(!root.join(fact["mediaPath"].as_str().unwrap()).exists());
        }
    }
}
