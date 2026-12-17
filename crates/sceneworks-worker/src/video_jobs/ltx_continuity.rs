//! Adapt project-owned LTX-2.3 takes to the native two-stage carry request.

use gen_core::ltx_continuity::{
    pcm_boundary, LtxCarryCapture, LtxCarryEnd, LtxCarryGeometry, LtxCarryInput, LtxCarrySink,
    LtxCarryState, LtxContinuity, LtxScene, LtxSceneSource,
};
use gen_core::GenerationRequest;
use gen_core_ltx::{
    ltx_continuity::{LtxCarryMemory, LtxCarryPlan},
    LtxModelFamily, LtxVariant,
};
use sceneworks_core::attempt_staging::StagedCompanionFile;
use sceneworks_core::options::ltx_continuity::{
    LtxContinuitySource, LtxSceneSourceOptions, LTX23_AUDIO_RATE, LTX_CONTINUITY_END_KEY,
    LTX_CONTINUITY_KEY, LTX_CONTINUITY_SCENE_KEY, LTX_CONTINUITY_SOURCE_KEY,
};
use sceneworks_core::project_store::{
    ltx_continuity_file_rel, H3ContinuityJoin, LtxContinuityAttachment, ProjectStore,
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::OpenOptions,
    path::Path,
    sync::{Arc, Mutex},
};

use super::continuity_output::{CapturedVideoTake, StagedVideoTake};
use super::{DecodedVideo, JobSnapshot, Settings, VideoRequest, WorkerError, WorkerResult};
use crate::generation_lane::staging::SharedAttemptStager;

pub(super) const CARRY_MEMORY_MODE: &str = "ltx23_continuity";
pub(super) const ROUTE_REQUIRED: &str =
    "Linked LTX-2.3 takes require an installed native LTX-2.3 Distilled provider.";

pub(super) struct PreparedLtxTake {
    pub native: LtxContinuity,
    received: Arc<Mutex<(Option<LtxCarryState>, bool)>>,
    attachment: LtxContinuityAttachment,
    geometry: LtxCarryGeometry,
    parent_digest: Option<[u8; 32]>,
    end_digest: Option<[u8; 32]>,
    scene_origin_digest: Option<[u8; 32]>,
    scene_selected_digest: Option<[u8; 32]>,
    settings: Value,
}

struct TakeReader<'a> {
    settings: &'a Settings,
    job: &'a JobSnapshot,
    request: &'a VideoRequest,
    loaded: BTreeMap<String, (LtxCarryState, LtxContinuityAttachment, u64)>,
}

impl TakeReader<'_> {
    async fn load(
        &mut self,
        key: &str,
        asset_id: &str,
    ) -> WorkerResult<(LtxCarryState, LtxContinuityAttachment)> {
        let project = self
            .job
            .project_id
            .as_deref()
            .filter(|id| *id == self.request.project_id)
            .ok_or_else(|| invalid_source("does not belong to the authorized job project"))?;
        let frozen: LtxContinuitySource = self
            .job
            .payload
            .get(key)
            .cloned()
            .and_then(|value| serde_json::from_value(value).ok())
            .ok_or_else(|| invalid_source("was not verified when this job was queued"))?;
        if frozen.project_id != project || frozen.asset_id != asset_id {
            return Err(invalid_source("does not match the verified job source"));
        }
        if let Some((state, attachment, size)) = self.loaded.get(asset_id) {
            verify_snapshot(&frozen, project, asset_id, attachment, *size)?;
            return Ok((state.clone(), attachment.clone()));
        }
        let store = ProjectStore::new(self.settings.data_dir.clone(), "worker");
        let project_id = project.to_owned();
        let selected_id = asset_id.to_owned();
        let (file, attachment, asset) = crate::load_progress::spawn_blocking(move || {
            store.open_ltx_continuity_with_asset(&project_id, &selected_id)
        })
        .await
        .map_err(|error| crate::task_join_error("open linked LTX state", error))??;
        let size = file.metadata()?.len();
        verify_snapshot(&frozen, project, asset_id, &attachment, size)?;
        let expected = (self.request.width, self.request.height);
        if (
            asset.pointer("/file/width").and_then(Value::as_u64),
            asset.pointer("/file/height").and_then(Value::as_u64),
        ) != (Some(u64::from(expected.0)), Some(u64::from(expected.1)))
            || (frozen.width, frozen.height) != expected
            || attachment.fps != self.request.fps
        {
            return Err(invalid_source(
                "does not match this LTX-2.3 canvas or frame rate",
            ));
        }
        let available = crate::admission::budget::probe_host_ram_pre_guard_snapshot()
            .await
            .ok()
            .and_then(|snapshot| {
                snapshot
                    .domain(sceneworks_core::admission::BudgetDomain::HostRam)
                    .map(sceneworks_core::admission::DomainBudget::free_bytes)
            });
        admit_host(size, available)?;
        let state = crate::load_progress::spawn_blocking(move || LtxCarryState::read_from(file))
            .await
            .map_err(|error| crate::task_join_error("read linked LTX state", error))?
            .map_err(|_| invalid_source("is corrupt or incomplete"))?;
        let meta = state.metadata();
        if digest_string(&state) != attachment.digest
            || meta.geometry.width != frozen.width
            || meta.geometry.height != frozen.height
            || meta.geometry.fps != attachment.fps
            || meta.start_frame != attachment.start_frame
            || meta.geometry.frames != attachment.window_frames
            || meta.tail_frames != attachment.tail_frames
            || meta.head_frames != attachment.head_frames
            || meta.audio_enabled != attachment.has_audio
            || meta.parent.is_some() != attachment.parent_asset_id.is_some()
            || meta.end_anchor.is_some() != attachment.end_anchor_asset_id.is_some()
            || meta.parent.map(|_| meta.start_frame)
                != attachment.join.as_ref().map(|join| join.start_frame)
        {
            return Err(invalid_source(
                "does not match the project's saved attachment",
            ));
        }
        self.loaded.insert(
            asset_id.to_owned(),
            (state.clone(), attachment.clone(), size),
        );
        Ok((state, attachment))
    }
}

fn verify_snapshot(
    frozen: &LtxContinuitySource,
    project: &str,
    id: &str,
    attachment: &LtxContinuityAttachment,
    size: u64,
) -> WorkerResult<()> {
    if attachment.version != 1
        || !frozen.matches_parent(project, id, &attachment.digest)
        || frozen.state_bytes != size
        || frozen.start_frame != attachment.start_frame
        || frozen.fps != attachment.fps
        || frozen.tail_frames as usize != attachment.tail_frames
        || frozen.window_frames as usize != attachment.window_frames
        || frozen.head_frames.map(|head| head as usize) != attachment.head_frames
        || frozen.has_audio != attachment.has_audio
        || frozen
            .scene_origin_asset_id
            .as_ref()
            .is_some_and(|origin| origin != &attachment.scene_origin_asset_id)
    {
        return Err(invalid_source(
            "changed since this job's source was verified",
        ));
    }
    Ok(())
}

impl PreparedLtxTake {
    pub(super) async fn resolve(
        settings: &Settings,
        job: &JobSnapshot,
        request: &VideoRequest,
        project_path: &Path,
        frames: u32,
    ) -> WorkerResult<Option<Self>> {
        let Some(options) = request
            .ltx_continuity(frames)
            .map_err(WorkerError::InvalidPayload)?
        else {
            return Ok(None);
        };
        let mut reader = TakeReader {
            settings,
            job,
            request,
            loaded: BTreeMap::new(),
        };
        let mut scene_origin = None;
        let input = if let Some(overlap) = &options.overlap {
            let asset_id = request
                .source_clip_asset_id
                .as_deref()
                .ok_or_else(|| invalid_source("is required for linked Extend"))?;
            let (state, attachment) = reader.load(LTX_CONTINUITY_SOURCE_KEY, asset_id).await?;
            scene_origin = Some(attachment.scene_origin_asset_id);
            Some(LtxCarryInput {
                state,
                overlap_frames: overlap.overlap_frames as usize,
                regenerate_frames: overlap.regenerate_frames as usize,
                audio_hold_frames: overlap.audio_hold_frames as usize,
            })
        } else {
            None
        };
        let end = if let Some(end) = &options.end_anchor {
            let (state, _) = reader.load(LTX_CONTINUITY_END_KEY, &end.asset_id).await?;
            Some(LtxCarryEnd {
                state,
                frames: end.frames as usize,
                audio_hold_frames: end.audio_hold_frames as usize,
            })
        } else {
            None
        };
        let source = match options.scene.source {
            LtxSceneSourceOptions::Inherit => LtxSceneSource::Inherit,
            LtxSceneSourceOptions::Reset => {
                scene_origin = None;
                LtxSceneSource::Reset
            }
            LtxSceneSourceOptions::Replace => {
                let asset_id = options
                    .scene
                    .asset_id
                    .as_deref()
                    .ok_or_else(|| invalid_source("needs a replacement scene asset"))?;
                let (state, attachment) = reader.load(LTX_CONTINUITY_SCENE_KEY, asset_id).await?;
                scene_origin = Some(attachment.scene_origin_asset_id);
                LtxSceneSource::Replace(state)
            }
        };
        let received = Arc::new(Mutex::new((None, false)));
        let slot = received.clone();
        let native = LtxContinuity {
            input,
            end,
            capture: Some(LtxCarryCapture {
                tail_frames: options.capture_tail_frames as usize,
                head_frames: options.capture_head_frames.map(|head| head as usize),
                sink: LtxCarrySink::new(move |state| {
                    let mut result = slot.lock().unwrap_or_else(|poison| poison.into_inner());
                    if result.0.is_none() {
                        result.0 = Some(state);
                    } else {
                        result.1 = true;
                    }
                }),
            }),
            scene: LtxScene {
                source,
                strength: options.scene.strength,
            },
        };
        let mut carrier = GenerationRequest {
            width: request.width,
            height: request.height,
            frames: Some(frames),
            fps: Some(request.fps),
            video_mode: (!options.audio_enabled).then(|| "no_audio".into()),
            ..GenerationRequest::default()
        };
        carrier.extensions.ltx_mut().continuity = Some(native.clone());
        let plan = native_plan(&carrier)
            .map_err(native_error)?
            .ok_or_else(|| invalid_source("has no native plan"))?;
        let memory = plan.memory().map_err(native_error)?;
        require_disk(project_path, memory.capture_storage_bytes)?;
        let join = plan
            .join()
            .map(|join| {
                let previous = join.previous_audio_samples(LTX23_AUDIO_RATE)?;
                let incoming = join.incoming_audio_samples(LTX23_AUDIO_RATE)?;
                let silence = join.previous_silence_samples(LTX23_AUDIO_RATE)?;
                Ok::<_, gen_core::Error>(H3ContinuityJoin {
                    start_frame: join.start_frame,
                    video_join_frame: join.video_join_frame,
                    audio_join_frame: join.audio_join_frame,
                    drop_previous_frames: join.drop_previous_frames,
                    drop_incoming_frames: join.drop_incoming_frames,
                    net_added_frames: frames as usize
                        - join.drop_previous_frames
                        - join.drop_incoming_frames,
                    previous_audio_samples: Some([previous.start, previous.end]),
                    previous_silence_samples: (silence != 0).then_some(silence),
                    incoming_audio_samples: options
                        .audio_enabled
                        .then_some([incoming.start, incoming.end]),
                })
            })
            .transpose()
            .map_err(native_error)?;
        let scene_selected_digest = plan.scene_state().map(LtxCarryState::digest);
        let scene_origin_digest = plan.scene_state().map(|state| {
            state
                .metadata()
                .scene_source
                .unwrap_or_else(|| state.digest())
        });
        let parent_digest = plan.input_state().map(LtxCarryState::digest);
        let end_digest = plan.end_state().map(LtxCarryState::digest);
        Ok(Some(Self {
            native,
            received,
            parent_digest,
            end_digest,
            scene_origin_digest,
            scene_selected_digest,
            geometry: plan.geometry(),
            attachment: LtxContinuityAttachment {
                version: 1,
                digest: String::new(),
                scene_origin_asset_id: scene_origin.unwrap_or_default(),
                scene_source_asset_id: options.scene.asset_id.clone(),
                parent_asset_id: request
                    .source_clip_asset_id
                    .clone()
                    .filter(|_| parent_digest.is_some()),
                end_anchor_asset_id: options.end_anchor.as_ref().map(|end| end.asset_id.clone()),
                replaces_asset_id: options.replaces_asset_id.clone(),
                tail_frames: options.capture_tail_frames as usize,
                head_frames: options.capture_head_frames.map(|head| head as usize),
                window_frames: frames as usize,
                fps: request.fps,
                start_frame: plan.start_frame(),
                has_audio: options.audio_enabled,
                join,
            },
            settings: serde_json::to_value(options).map_err(WorkerError::Json)?,
        }))
    }

    pub(super) fn finish(
        self,
        decoded: &mut DecodedVideo,
        raw_settings: &mut Value,
    ) -> WorkerResult<()> {
        let mut received = self
            .received
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let state = received.0.take().filter(|_| !received.1).ok_or_else(|| {
            WorkerError::Engine("LTX-2.3 did not return exactly one native linked state.".into())
        })?;
        let meta = state.metadata();
        let geometry = meta.geometry;
        let end = meta
            .start_frame
            .checked_add(geometry.frames as u64)
            .ok_or_else(|| invalid_source("overflows its frame clock"))?;
        let samples = pcm_boundary(end, geometry.fps, LTX23_AUDIO_RATE).map_err(native_error)?
            - pcm_boundary(meta.start_frame, geometry.fps, LTX23_AUDIO_RATE)
                .map_err(native_error)?;
        let audio_matches = match &decoded.audio {
            Some(audio) => {
                meta.audio_enabled
                    && audio.sample_rate == LTX23_AUDIO_RATE
                    && audio.channels == 2
                    && audio.samples.len() as u64 == samples * 2
            }
            None => !meta.audio_enabled,
        };
        if meta.parent != self.parent_digest
            || meta.end_anchor != self.end_digest
            || meta.scene_source != self.scene_origin_digest
            || meta.sampling.scene_reference != self.scene_selected_digest
            || meta.start_frame != self.attachment.start_frame
            || meta.tail_frames != self.attachment.tail_frames
            || meta.head_frames != self.attachment.head_frames
            || meta.audio_enabled != self.attachment.has_audio
            || geometry != self.geometry
            || decoded.frames.len() != geometry.frames
            || decoded.fps != geometry.fps
            || decoded
                .frames
                .iter()
                .any(|frame| (frame.width, frame.height) != (geometry.width, geometry.height))
            || !audio_matches
        {
            return Err(WorkerError::Engine(
                "LTX-2.3 media does not match its native linked continuity state.".into(),
            ));
        }
        raw_settings[LTX_CONTINUITY_KEY] = self.settings.clone();
        let mut attachment = self.attachment;
        attachment.digest = digest_string(&state);
        decoded.continuity_capture = Some(CapturedVideoTake::Ltx(Box::new(CapturedLtxTake {
            state,
            attachment,
            settings: self.settings,
        })));
        Ok(())
    }
}

pub(super) struct CapturedLtxTake {
    state: LtxCarryState,
    attachment: LtxContinuityAttachment,
    settings: Value,
}

impl CapturedLtxTake {
    pub(super) async fn stage(
        mut self,
        stager: &SharedAttemptStager,
        asset_id: &str,
    ) -> WorkerResult<StagedVideoTake> {
        if self.attachment.scene_origin_asset_id.is_empty() {
            self.attachment.scene_origin_asset_id = asset_id.to_owned();
        }
        let target_path = ltx_continuity_file_rel(asset_id)?;
        let (staged_path, path) = stager
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .prepare_staged_target(&target_path)?;
        let state = self.state;
        crate::load_progress::spawn_blocking(move || {
            let needed = state.metadata().max_state_bytes().map_err(native_error)?;
            require_disk(path.parent().expect("staged companion directory"), needed)?;
            let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
            state.write_to(&mut file).map_err(native_error)?;
            file.sync_all()?;
            Ok::<_, WorkerError>(())
        })
        .await
        .map_err(|error| crate::task_join_error("write linked LTX state", error))??;
        Ok(StagedVideoTake {
            attachment_key: LTX_CONTINUITY_KEY,
            attachment: serde_json::to_value(self.attachment).map_err(WorkerError::Json)?,
            settings_key: "ltxContinuitySettings",
            settings: self.settings,
            companion: StagedCompanionFile {
                staged_path,
                target_path,
            },
        })
    }
}

fn require_disk(path: &Path, needed: u64) -> WorkerResult<()> {
    let available = sceneworks_core::disk::disk_free_bytes(path)?;
    if available < needed {
        return Err(WorkerError::InvalidPayload(format!("Saving linked LTX-2.3 state needs {needed} bytes. Only {available} bytes are available.")));
    }
    Ok(())
}

fn native_plan(request: &GenerationRequest) -> gen_core::Result<Option<LtxCarryPlan>> {
    LtxCarryPlan::build(
        request,
        LtxModelFamily::Ltx23,
        LtxVariant::Distilled,
        LtxCarryGeometry {
            width: request.width,
            height: request.height,
            frames: request.frames.unwrap_or(0) as usize,
            fps: request.fps.unwrap_or(24),
        },
    )
}

pub(super) fn memory_allowance(
    request: &GenerationRequest,
) -> gen_core::Result<Option<LtxCarryMemory>> {
    native_plan(request)?.map(|plan| plan.memory()).transpose()
}

fn digest_string(state: &LtxCarryState) -> String {
    format!(
        "{:x}",
        sha2::digest::Output::<sha2::Sha256>::from(state.digest())
    )
}

pub(super) fn admit_host(needed: u64, available: Option<u64>) -> WorkerResult<()> {
    match crate::admission::video::admit_video_host_ram(
        "ltx_2_3",
        CARRY_MEMORY_MODE,
        needed,
        available,
    ) {
        crate::admission::AdmissionDecision::Refuse(refusal) => {
            Err(crate::admission::refusal_to_worker_error(refusal))
        }
        _ => Ok(()),
    }
}

fn native_error(error: gen_core::Error) -> WorkerError {
    crate::classify_engine_error("LTX-2.3 linked continuation", error)
}

fn invalid_source(reason: &str) -> WorkerError {
    WorkerError::InvalidPayload(format!("The selected LTX-2.3 continuity state {reason}."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn ltx23_resolves_persisted_motion_scene_and_end_roles_from_project_sidecars() {
        use gen_core::ltx_continuity::{LtxCarryMetadata, LtxCarrySampling, LtxCarryStageBuffers};
        use sceneworks_core::contracts::JobType;
        use sceneworks_core::jobs_store::{CreateJob, JobsStore};
        use serde_json::json;

        let root = tempfile::tempdir().unwrap();
        let store = ProjectStore::new(root.path(), "worker-test");
        let project = store.create_project("Three linked LTX roles").unwrap();
        let project_path = Path::new(&project.path);
        let geometry = LtxCarryGeometry {
            width: 256,
            height: 256,
            frames: 65,
            fps: 24,
        };
        let mut sources = Vec::new();
        for (ordinal, id) in ["motion", "scene", "end"].into_iter().enumerate() {
            let metadata = LtxCarryMetadata {
                geometry,
                weights: [5; 32],
                start_frame: 0,
                tail_frames: 25,
                head_frames: Some(25),
                audio_enabled: true,
                parent: None,
                end_anchor: None,
                scene_source: None,
                sampling: LtxCarrySampling {
                    seed: ordinal as u64,
                    stage1_steps: 8,
                    stage2_steps: 3,
                    invocation: [3; 32],
                    scene_strength: 0.0,
                    solver: "euler".to_owned(),
                    overlap: None,
                    end: None,
                    scene_anchor_row: None,
                    scene_reset: false,
                    scene_reference: None,
                },
            };
            let buffers = metadata
                .value_counts()
                .unwrap()
                .map(|counts| LtxCarryStageBuffers {
                    video_tail: vec![1.0; counts[0]],
                    video_head: vec![2.0; counts[1]],
                    audio_tail: vec![3.0; counts[2]],
                    audio_head: vec![4.0; counts[3]],
                    scene: vec![5.0; counts[4]].into(),
                });
            let state = LtxCarryState::new(metadata, buffers).unwrap();
            let digest = digest_string(&state);
            let carry_path = project_path.join(ltx_continuity_file_rel(id).unwrap());
            std::fs::create_dir_all(carry_path.parent().unwrap()).unwrap();
            state
                .write_to(std::fs::File::create(&carry_path).unwrap())
                .unwrap();
            let media_path = format!("assets/videos/set/{id}.mp4");
            let movie = project_path.join(&media_path);
            std::fs::create_dir_all(movie.parent().unwrap()).unwrap();
            std::fs::write(movie, b"portable media fixture").unwrap();
            let fact = json!({
                "assetId": id, "displayName": id, "type": "video", "mimeType": "video/mp4",
                "model": "ltx_2_3", "mode": "text_to_video",
                "width": 256, "height": 256, "encodedFrameCount": 65, "encodedFps": 24,
                "hasAudio": true, "mediaPath": media_path, "createdAt": "2026-12-17T00:00:00Z",
                LTX_CONTINUITY_KEY: {
                    "version":1, "digest":digest, "sceneOriginAssetId":id, "startFrame":0,
                    "tailFrames":25, "headFrames":25, "windowFrames":65, "fps":24, "hasAudio":true
                },
                "ltxContinuitySettings": {
                    "captureTailFrames":25, "captureHeadFrames":25, "scene":{"source":"inherit","strength":0}
                },
                "ltxInputs": {}
            });
            let sidecar = store
                .persist_generated_asset(&project.id, "fixture-job", "set", &fact)
                .unwrap();
            assert_eq!(sidecar.pointer("/recipe/model"), Some(&json!("ltx_2_3")));
            assert!(sidecar.get("model").is_none());
            let snapshot = LtxContinuitySource {
                project_id: project.id.clone(),
                asset_id: id.to_owned(),
                digest,
                width: 256,
                height: 256,
                fps: 24,
                start_frame: 0,
                tail_frames: 25,
                window_frames: 65,
                has_audio: true,
                state_bytes: std::fs::metadata(carry_path).unwrap().len(),
                head_frames: Some(25),
                scene_origin_asset_id: Some(id.to_owned()),
            };
            sources.push((state.digest(), snapshot));
        }
        let manifest =
            sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
        let model = manifest["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == "ltx_2_3")
            .unwrap();
        let payload = json!({
            "projectId": project.id, "model": "ltx_2_3", "modelManifestEntry": model, "mode": "extend_clip", "prompt": "The movement continues.",
            "width": 256, "height": 256, "fps": 24, "duration": 65.0 / 24.0,
            "sourceClipAssetId": "motion",
            LTX_CONTINUITY_SOURCE_KEY: sources[0].1,
            LTX_CONTINUITY_SCENE_KEY: sources[1].1,
            LTX_CONTINUITY_END_KEY: sources[2].1,
            "advanced": {"ltxContinuity":{
                "captureTailFrames":25, "captureHeadFrames":25, "overlapFrames":25, "regenerateFrames":8,
                "audioHoldFrames":12, "scene":{"source":"replace", "assetId":"scene", "strength":0.25},
                "endAnchor":{"assetId":"end", "frames":17}
            }}
        }).as_object().unwrap().clone();
        let request = VideoRequest::from_resolved(&payload, &payload).unwrap();
        assert_eq!((request.width, request.height, request.fps), (256, 256, 24));
        let jobs = JobsStore::new(root.path().join("worker-fixture.sqlite"));
        jobs.initialize().unwrap();
        let job = jobs
            .create_job(CreateJob {
                job_type: JobType::VideoExtend,
                project_id: Some(project.id),
                project_name: None,
                payload,
                requested_gpu: "auto".into(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status: None,
                memory_warning: None,
            })
            .unwrap();
        let mut settings = crate::test_env::offline_settings();
        settings.data_dir = root.path().to_path_buf();
        let resolved = PreparedLtxTake::resolve(&settings, &job, &request, project_path, 65)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(resolved.parent_digest, Some(sources[0].0));
        assert_eq!(resolved.scene_selected_digest, Some(sources[1].0));
        assert_eq!(resolved.end_digest, Some(sources[2].0));
        assert_eq!(resolved.attachment.scene_origin_asset_id, "scene");
        assert_eq!(
            resolved.attachment.scene_source_asset_id.as_deref(),
            Some("scene")
        );
        let join = resolved.attachment.join.unwrap();
        assert_eq!(
            (
                join.start_frame,
                join.video_join_frame,
                join.audio_join_frame
            ),
            (40, 57, 52)
        );
        assert_eq!(join.previous_audio_samples, Some([0, 104_000]));
        assert_eq!(join.incoming_audio_samples, Some([24_000, 130_000]));
    }

    #[test]
    fn ltx23_frozen_source_rejects_same_size_replacement_and_cross_project() {
        let mut state = LtxContinuityAttachment {
            version: 1,
            digest: "a".repeat(64),
            scene_origin_asset_id: "scene".into(),
            parent_asset_id: None,
            start_frame: 0,
            tail_frames: 25,
            head_frames: Some(25),
            window_frames: 65,
            fps: 24,
            has_audio: false,
            scene_source_asset_id: None,
            end_anchor_asset_id: None,
            replaces_asset_id: None,
            join: None,
        };
        let fixed = LtxContinuitySource {
            project_id: "project".into(),
            asset_id: "asset".into(),
            digest: state.digest.clone(),
            width: 384,
            height: 256,
            fps: 24,
            start_frame: 0,
            tail_frames: 25,
            window_frames: 65,
            has_audio: false,
            state_bytes: 12_000,
            head_frames: Some(25),
            scene_origin_asset_id: Some("scene".into()),
        };
        assert!(verify_snapshot(&fixed, "project", "asset", &state, 12_000).is_ok());
        assert!(verify_snapshot(&fixed, "other-project", "asset", &state, 12_000).is_err());
        state.digest = "b".repeat(64);
        assert!(verify_snapshot(&fixed, "project", "asset", &state, 12_000).is_err());
    }
}
