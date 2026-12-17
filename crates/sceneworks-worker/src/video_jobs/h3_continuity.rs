//! Adapt project-owned H3 carry attachments to the native render request.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gen_core::h3_continuity::{
    clock_boundary, H3CarryCapture, H3CarryInput, H3CarryMetadata, H3CarrySink, H3CarryState,
    H3Continuity, H3EndAnchor, H3_CONTINUITY_FPS,
};
use gen_core::h3_protection::{
    H3Protection, H3ProtectionAttention, H3SceneAnchor, H3SceneFrame, H3SceneSource,
};
use sceneworks_core::admission::{
    h3_continuity::h3_capture_state_bytes_with_head, BudgetDomain, DomainBudget,
};
use sceneworks_core::attempt_staging::{StagedCompanionFile, STAGED_COMPANIONS_KEY};
use sceneworks_core::options::h3_continuity::{
    H3ContinuitySource, H3SceneFrame as SceneFrameOption, H3SceneSelection, H3_CONTINUITY_END_KEY,
    H3_CONTINUITY_KEY, H3_CONTINUITY_SCENE_KEY, H3_CONTINUITY_SOURCE_KEY,
};
use sceneworks_core::project_store::{
    h3_continuity_file_rel, H3ContinuityAttachment, H3ContinuityJoin, ProjectStore,
    H3_CONTINUITY_ATTACHMENT_KEY, H3_CONTINUITY_SETTINGS_KEY,
};
use serde_json::Value;

use super::minimax_h3::{minimax_h3_catalog_checkpoint, MINIMAX_H3_AUDIO_SAMPLE_RATE};
use super::{DecodedVideo, JobSnapshot, Settings, VideoRequest, WorkerError, WorkerResult};
use crate::generation_lane::staging::SharedAttemptStager;

pub(super) fn native_route_required() -> WorkerError {
    WorkerError::InvalidPayload(
        "Linked MiniMax-H3 takes require an available native MiniMax-H3 model and worker."
            .to_owned(),
    )
}

fn source_error(reason: &str) -> WorkerError {
    WorkerError::InvalidPayload(format!(
        "The selected clip's saved MiniMax-H3 continuity {reason}. Choose a compatible linked take, or turn off linked continuity to use ordinary Extend."
    ))
}

pub(super) fn explain_native_refusal(
    carry: Option<&PreparedH3Take>,
    error: WorkerError,
) -> WorkerError {
    match error {
        WorkerError::Engine(detail)
            if carry.is_some()
                && detail.contains("minimax-h3 continuity:") =>
        {
            WorkerError::InvalidPayload(format!(
                "{detail}. Choose a compatible linked take, or turn off linked continuity to use ordinary Extend."
            ))
        }
        other => other,
    }
}

struct H3TakeSource {
    parent_asset_id: String,
    digest: [u8; 32],
    join: H3ContinuityJoin,
}

#[derive(Default)]
struct H3TakeLineage {
    motion: Option<H3TakeSource>,
    scene_origin_asset_id: Option<String>,
    scene_source_digest: Option<[u8; 32]>,
    scene_source_asset_id: Option<String>,
    end_anchor: Option<(String, [u8; 32])>,
    replaces_asset_id: Option<String>,
}

pub(super) struct PreparedH3Take {
    pub(super) protection: Option<Box<H3Protection>>,
    pub(super) native_request: Option<H3Continuity>,
    received: Arc<Mutex<Option<H3CarryState>>>,
    lineage: H3TakeLineage,
    settings: Value,
}

impl PreparedH3Take {
    pub(super) async fn resolve(
        settings: &Settings,
        job: &JobSnapshot,
        request: &VideoRequest,
        project_path: &Path,
        frames: u32,
    ) -> WorkerResult<Option<Self>> {
        let Some(options) = request
            .h3_continuity(frames)
            .map_err(WorkerError::InvalidPayload)?
        else {
            return Ok(None);
        };

        let capture_bytes = h3_capture_state_bytes_with_head(
            request.width,
            request.height,
            frames,
            options.capture_tail_frames,
            options.capture_head_frames,
            true, // Fresh captures establish a scene; linked captures can inherit it.
        )
        .map_err(|error| {
            crate::classify_engine_error("H3 continuity storage planning failed", error)
        })?;
        let project_path = project_path.to_path_buf();
        crate::load_progress::spawn_blocking(move || {
            check_state_disk(&project_path, capture_bytes)
        })
        .await
        .map_err(|error| crate::task_join_error("check H3 continuity disk space", error))??;

        let checkpoint =
            minimax_h3_catalog_checkpoint(&request.model).ok_or_else(native_route_required)?;
        let mut reader = H3TakeReader {
            settings,
            job,
            request,
            checkpoint,
            loaded: BTreeMap::new(),
        };
        let mut lineage = H3TakeLineage {
            replaces_asset_id: options.replaces_asset_id.clone(),
            ..Default::default()
        };
        let input = if let Some(overlap) = options.overlap.as_ref() {
            let asset_id = request
                .source_clip_asset_id
                .as_deref()
                .ok_or_else(|| source_error("requires a source clip"))?;
            let (state, attachment) = reader.load(H3_CONTINUITY_SOURCE_KEY, asset_id).await?;
            overlap
                .validate_source(
                    attachment.tail_frames as u32,
                    attachment.window_frames as u32,
                    attachment.has_audio,
                )
                .map_err(WorkerError::InvalidPayload)?;
            let input = H3CarryInput {
                state,
                overlap_frames: overlap.overlap_frames as usize,
                regenerate_frames: overlap.regenerate_frames as usize,
                audio_hold_frames: overlap.audio_hold_frames as usize,
            };
            let join = plan_join(&input, checkpoint, frames as usize, request.fps)?;
            lineage.scene_origin_asset_id = Some(attachment.scene_origin_asset_id);
            lineage.scene_source_digest = Some(native_scene_source_digest(&input.state));
            lineage.motion = Some(H3TakeSource {
                parent_asset_id: asset_id.to_owned(),
                digest: input.state.digest(),
                join,
            });
            Some(input)
        } else {
            None
        };
        let end = if let Some(end) = options.end_anchor.as_ref() {
            let (state, attachment) = reader.load(H3_CONTINUITY_END_KEY, &end.asset_id).await?;
            end.validate_source(
                attachment.head_frames.map(|n| n as u32),
                attachment.has_audio,
            )
            .map_err(WorkerError::InvalidPayload)?;
            lineage.end_anchor = Some((end.asset_id.clone(), state.digest()));
            Some(H3EndAnchor {
                state,
                frames: end.frames as usize,
                audio_hold_frames: end.audio_hold_frames as usize,
            })
        } else {
            None
        };
        let protection = if options.initializes_scene_tail() {
            // No motion parent or selected scene. Reset only changes capture format here;
            // a held end still guides sampling, while capture keeps the last unheld plane.
            Some(Box::new(fresh_scene_capture()))
        } else if let Some(protection) = options.protection.as_ref() {
            let scene = match protection.scene {
                H3SceneSelection::Inherit => H3SceneSource::Inherit,
                H3SceneSelection::Reset => {
                    lineage.scene_origin_asset_id = None;
                    lineage.scene_source_digest = None;
                    H3SceneSource::Reset
                }
                H3SceneSelection::Replace => {
                    let id = protection
                        .scene_asset_id
                        .as_deref()
                        .ok_or_else(|| source_error("requires a scene reference asset"))?;
                    let (state, attachment) = reader.load(H3_CONTINUITY_SCENE_KEY, id).await?;
                    if attachment.legacy_end_held_scene() {
                        return Err(WorkerError::InvalidPayload(
                            "This legacy scene ends on another take's held anchor. Choose a different scene take or render a scene reset.".to_owned(),
                        ));
                    }
                    lineage.scene_origin_asset_id = Some(attachment.scene_origin_asset_id);
                    lineage.scene_source_asset_id = Some(id.to_owned());
                    lineage.scene_source_digest = Some(native_scene_source_digest(&state));
                    H3SceneSource::Replace(state)
                }
            };
            if protection.needs_scene_tail() {
                let selected = match &scene {
                    H3SceneSource::Inherit => input.as_ref().map(|source| &source.state),
                    H3SceneSource::Replace(state) => Some(state),
                    H3SceneSource::Reset => None,
                };
                if !selected.is_some_and(native_scene_tail_available) {
                    return Err(WorkerError::InvalidPayload(
                        "The selected H3 scene has no clean tail. Choose an opening anchor or render a scene reset to save a clean tail.".to_owned(),
                    ));
                }
            }
            let anchor = |option: sceneworks_core::options::h3_continuity::H3SceneAnchorOptions| {
                H3SceneAnchor {
                    frame: match option.frame {
                        SceneFrameOption::Origin => H3SceneFrame::Origin,
                        SceneFrameOption::Tail => H3SceneFrame::Tail,
                    },
                    start_step: option.start_step as usize,
                }
            };
            Some(Box::new(H3Protection {
                scene,
                front: protection.front.map(anchor),
                trailing: protection.trailing.map(anchor),
                context_noise: protection.context_noise,
                attention: protection
                    .attention
                    .as_ref()
                    .map(|attention| H3ProtectionAttention {
                        balance: attention.balance,
                        blocks: attention
                            .blocks
                            .iter()
                            .map(|&block| block as usize)
                            .collect(),
                    }),
            }))
        } else {
            None
        };

        let received = Arc::new(Mutex::new(None));
        let slot = Arc::clone(&received);
        let sink = H3CarrySink::new(move |state| {
            *slot.lock().unwrap_or_else(|poison| poison.into_inner()) = Some(state);
        });
        Ok(Some(Self {
            protection,
            native_request: Some(H3Continuity {
                input,
                end,
                capture: Some(H3CarryCapture {
                    tail_frames: options.capture_tail_frames as usize,
                    head_frames: options.capture_head_frames.map(|n| n as usize),
                    sink,
                }),
            }),
            received,
            lineage,
            settings: serde_json::to_value(options).map_err(WorkerError::Json)?,
        }))
    }
}

fn fresh_scene_capture() -> H3Protection {
    H3Protection {
        scene: H3SceneSource::Reset,
        front: None,
        trailing: None,
        context_noise: 0.0,
        attention: None,
    }
}

struct H3TakeReader<'a> {
    settings: &'a Settings,
    job: &'a JobSnapshot,
    request: &'a VideoRequest,
    checkpoint: gen_core::H3Checkpoint,
    loaded: BTreeMap<String, (H3CarryState, H3ContinuityAttachment, u64)>,
}

impl H3TakeReader<'_> {
    async fn load(
        &mut self,
        key: &str,
        asset_id: &str,
    ) -> WorkerResult<(H3CarryState, H3ContinuityAttachment)> {
        let project_id = self
            .job
            .project_id
            .as_deref()
            .filter(|project| *project == self.request.project_id)
            .ok_or_else(|| source_error("does not belong to this job's project"))?;
        let queued: H3ContinuitySource = self
            .job
            .payload
            .get(key)
            .cloned()
            .and_then(|value| serde_json::from_value(value).ok())
            .ok_or_else(|| source_error("was not verified when this job was queued"))?;
        if let Some((state, attachment, size)) = self.loaded.get(asset_id) {
            verify_queued_attachment(&queued, project_id, asset_id, attachment, *size)?;
            return Ok((state.clone(), attachment.clone()));
        }
        let data_dir = self.settings.data_dir.clone();
        let source_project_id = project_id.to_owned();
        let source_id = asset_id.to_owned();
        let (file, attachment) = crate::load_progress::spawn_blocking(move || {
            ProjectStore::new(data_dir, "worker")
                .open_h3_continuity(&source_project_id, &source_id)
                .map_err(|_| source_error("is unavailable in this project"))
        })
        .await
        .map_err(|error| crate::task_join_error("open H3 continuity", error))??;
        let size = file.metadata()?.len();
        verify_queued_attachment(&queued, project_id, asset_id, &attachment, size)?;
        let available = crate::admission::budget::probe_host_ram_pre_guard_snapshot()
            .await
            .ok()
            .and_then(|snapshot| {
                snapshot
                    .domain(BudgetDomain::HostRam)
                    .map(DomainBudget::free_bytes)
            });
        crate::video_admission::admit_h3_host_bytes(size, available)?;
        let state = crate::load_progress::spawn_blocking(move || {
            H3CarryState::read_from(file).map_err(|_| source_error("is unreadable or corrupt"))
        })
        .await
        .map_err(|error| crate::task_join_error("read H3 continuity", error))??;
        verify_attachment(&state, &attachment)?;
        let metadata = state.metadata();
        if (metadata.geometry.width, metadata.geometry.height)
            != (self.request.width, self.request.height)
        {
            return Err(source_error("uses a different canvas size"));
        }
        if metadata.checkpoint != self.checkpoint {
            return Err(source_error("uses a different native H3 checkpoint"));
        }
        // Identical states can serve more than one role without holding duplicate native tensors.
        let state = self
            .loaded
            .values()
            .find(|(loaded, ..)| loaded == &state)
            .map_or_else(|| state.clone(), |(loaded, ..)| loaded.clone());
        self.loaded.insert(
            asset_id.to_owned(),
            (state.clone(), attachment.clone(), size),
        );
        Ok((state, attachment))
    }
}

fn native_scene_source_digest(state: &H3CarryState) -> [u8; 32] {
    state
        .metadata()
        .scene
        .as_ref()
        .and_then(|scene| scene.source)
        .unwrap_or_else(|| state.digest())
}

fn digest_string(state: &H3CarryState) -> String {
    format!(
        "{:x}",
        sha2::digest::Output::<sha2::Sha256>::from(state.digest())
    )
}

/// Bind the reopened attachment to the source admitted for this job, before reading its rows.
fn verify_queued_attachment(
    queued: &H3ContinuitySource,
    project_id: &str,
    asset_id: &str,
    attachment: &H3ContinuityAttachment,
    state_bytes: u64,
) -> WorkerResult<()> {
    if !queued.matches_parent(project_id, asset_id, &attachment.digest)
        || queued.state_bytes != state_bytes
        || queued.tail_frames as usize != attachment.tail_frames
        || queued.window_frames as usize != attachment.window_frames
        || queued.has_audio != attachment.has_audio
        || queued.head_frames.map(|n| n as usize) != attachment.head_frames
        || queued
            .has_scene_tail
            .is_some_and(|bound| bound != attachment.scene_tail_available())
        || queued
            .scene_origin_asset_id
            .as_ref()
            .is_some_and(|origin| origin != &attachment.scene_origin_asset_id)
    {
        return Err(source_error(
            "changed or no longer matches the source verified for this job",
        ));
    }
    Ok(())
}

fn native_scene_tail_available(state: &H3CarryState) -> bool {
    let meta = state.metadata();
    state.scene_tail().is_some()
        || (meta.scene.is_none() && meta.parent.is_none() && meta.end_anchor.is_none())
}

fn verify_attachment(
    state: &H3CarryState,
    attachment: &H3ContinuityAttachment,
) -> WorkerResult<()> {
    let meta = state.metadata();
    if attachment.digest != digest_string(state)
        || attachment.tail_frames != meta.tail_frames
        || attachment.head_frames != meta.head_frames
        || attachment.window_frames != meta.geometry.frames
        || attachment.has_audio != meta.geometry.has_audio()
        || attachment.has_scene_tail != state.scene_tail().is_some()
        || attachment.scene_tail_available() != native_scene_tail_available(state)
        || attachment.end_anchor_asset_id.is_some() != meta.end_anchor.is_some()
        || attachment.version != if meta.scene.is_some() { 2 } else { 1 }
        || attachment.parent_asset_id.is_some() != meta.parent.is_some()
        || attachment.join.as_ref().map(|join| join.start_frame)
            != meta.parent.map(|_| meta.start_frame)
    {
        return Err(source_error(
            "does not match the project's saved attachment",
        ));
    }
    Ok(())
}

/// Validate the stored layout and get the splice plan before loading the provider. The engine
/// independently checks the actual loaded codec geometry and sealed weight identity.
fn plan_join(
    input: &H3CarryInput,
    checkpoint: gen_core::H3Checkpoint,
    frames: usize,
    fps: u32,
) -> WorkerResult<H3ContinuityJoin> {
    let metadata = input.state.metadata();
    let mut geometry = metadata.geometry;
    geometry.frames = frames;
    if !geometry.has_audio() {
        // Current native providers render stereo even when previous motion comes from a silent take.
        geometry.audio_channels = usize::from(gen_core_h3::h3_memory::AUDIO_OUTPUT_CHANNELS);
        geometry.audio_features = usize::from(gen_core_h3::h3_plan::H3_AUDIO_LATENT_CHANNELS);
    }
    let mut request = gen_core::GenerationRequest {
        fps: Some(fps),
        ..Default::default()
    };
    request.extensions.h3_mut().continuity = Some(H3Continuity {
        input: Some(input.clone()),
        end: None,
        capture: None,
    });
    let plan =
        gen_core_h3::h3_continuity::prepare(&request, &geometry, checkpoint, metadata.weights)
            .map_err(|error| source_error(&format!("cannot be used here ({error})")))?
            .ok_or_else(|| source_error("could not be planned"))?;
    let join = plan
        .join()
        .ok_or_else(|| source_error("could not be joined"))?;
    let audio_range = |range: gen_core::Result<std::ops::Range<u64>>| {
        range
            .map(|range| [range.start, range.end])
            .map_err(|error| source_error(&format!("cannot be timed ({error})")))
    };
    let previous_audio_samples = Some(audio_range(
        join.previous_audio_samples(MINIMAX_H3_AUDIO_SAMPLE_RATE),
    )?);
    let incoming_audio_samples = Some(audio_range(
        join.incoming_audio_samples(MINIMAX_H3_AUDIO_SAMPLE_RATE),
    )?);
    let silence = join
        .previous_silence_samples(MINIMAX_H3_AUDIO_SAMPLE_RATE)
        .map_err(|error| source_error(&format!("cannot be timed ({error})")))?;
    Ok(H3ContinuityJoin {
        start_frame: join.start_frame,
        video_join_frame: join.video_join_frame,
        audio_join_frame: join.audio_join_frame,
        drop_previous_frames: join.drop_previous_frames,
        drop_incoming_frames: join.drop_incoming_frames,
        net_added_frames: frames - input.overlap_frames,
        previous_audio_samples,
        incoming_audio_samples,
        previous_silence_samples: (silence != 0).then_some(silence),
    })
}

pub(super) struct CapturedH3Take {
    state: H3CarryState,
    lineage: H3TakeLineage,
    settings: Value,
}

pub(super) fn finish_capture(
    carry: Option<PreparedH3Take>,
    mut decoded: DecodedVideo,
    mut raw_settings: Value,
) -> WorkerResult<(DecodedVideo, Value)> {
    if let Some(carry) = carry {
        let state = carry
            .received
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take()
            .ok_or_else(|| {
                WorkerError::Engine("MiniMax-H3 returned no linked continuity state.".to_owned())
            })?;
        validate_capture(&state, &decoded, carry.lineage.motion.as_ref())?;
        if state.metadata().end_anchor
            != carry.lineage.end_anchor.as_ref().map(|(_, digest)| *digest)
        {
            return Err(WorkerError::Engine(
                "MiniMax-H3 returned continuity state for a different end anchor.".to_owned(),
            ));
        }
        if state
            .metadata()
            .scene
            .as_ref()
            .is_some_and(|scene| scene.source != carry.lineage.scene_source_digest)
        {
            return Err(WorkerError::Engine(
                "MiniMax-H3 returned continuity state for a different scene reference.".to_owned(),
            ));
        }
        raw_settings[H3_CONTINUITY_KEY] = carry.settings.clone();
        decoded.h3_carry = Some(CapturedH3Take {
            state,
            lineage: carry.lineage,
            settings: carry.settings,
        });
    }
    Ok((decoded, raw_settings))
}

fn validate_capture(
    state: &H3CarryState,
    decoded: &DecodedVideo,
    source: Option<&H3TakeSource>,
) -> WorkerResult<()> {
    let meta = state.metadata();
    let geometry = meta.geometry;
    let dimensions_are_valid = decoded
        .frames
        .iter()
        .all(|frame| (frame.width, frame.height) == (geometry.width, geometry.height));
    let clock = |frame| clock_boundary(frame, MINIMAX_H3_AUDIO_SAMPLE_RATE).ok();
    let expected_samples = meta
        .start_frame
        .checked_add(geometry.frames as u64)
        .and_then(clock)
        .zip(clock(meta.start_frame))
        .and_then(|(end, start)| end.checked_sub(start));
    let audio_is_valid = match &decoded.audio {
        None => !geometry.has_audio(),
        Some(audio) => {
            geometry.has_audio()
                && audio.sample_rate == MINIMAX_H3_AUDIO_SAMPLE_RATE
                && audio.channels as usize == geometry.audio_channels
                && expected_samples.and_then(|count| count.checked_mul(u64::from(audio.channels)))
                    == Some(audio.samples.len() as u64)
        }
    };
    if meta.parent != source.map(|source| source.digest)
        || meta.start_frame != source.map_or(0, |source| source.join.start_frame)
        || decoded.fps != H3_CONTINUITY_FPS
        || decoded.frames.len() != geometry.frames
        || !dimensions_are_valid
        || !audio_is_valid
    {
        return Err(WorkerError::Engine(
            "MiniMax-H3 returned media that does not match its linked continuity state.".to_owned(),
        ));
    }
    Ok(())
}

pub(super) struct StagedH3Take {
    attachment: H3ContinuityAttachment,
    settings: Value,
    companion: StagedCompanionFile,
}

impl CapturedH3Take {
    pub(super) async fn stage(
        self,
        stager: &SharedAttemptStager,
        asset_id: &str,
    ) -> WorkerResult<StagedH3Take> {
        let target_path = h3_continuity_file_rel(asset_id)?;
        let (staged_path, abs) = stager
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .prepare_staged_target(&target_path)?;
        let metadata = self.state.metadata();
        let attachment = H3ContinuityAttachment {
            version: if metadata.scene.is_some() { 2 } else { 1 },
            digest: digest_string(&self.state),
            scene_origin_asset_id: self
                .lineage
                .scene_origin_asset_id
                .unwrap_or_else(|| asset_id.to_owned()),
            scene_source_asset_id: self.lineage.scene_source_asset_id,
            end_anchor_asset_id: self.lineage.end_anchor.map(|(id, _)| id),
            replaces_asset_id: self.lineage.replaces_asset_id,
            parent_asset_id: self
                .lineage
                .motion
                .as_ref()
                .map(|source| source.parent_asset_id.clone()),
            tail_frames: metadata.tail_frames,
            head_frames: metadata.head_frames,
            has_audio: metadata.geometry.has_audio(),
            has_scene_tail: self.state.scene_tail().is_some(),
            window_frames: metadata.geometry.frames,
            join: self.lineage.motion.map(|source| source.join),
        };
        let state = self.state;
        crate::load_progress::spawn_blocking(move || {
            // The native format permits at most 16 KiB of metadata, plus the magic, size
            // and checksum. The packed rows are written directly without an extra allocation.
            let stored_bytes = state_rows_bytes(state.metadata()).map_err(|error| {
                WorkerError::Engine(format!("Sizing MiniMax-H3 continuity failed: {error}"))
            })? + (16 * 1024 + 44);
            let parent = abs.parent().ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "Missing the project directory for linked MiniMax-H3 state.".to_owned(),
                )
            })?;
            check_state_disk(parent, stored_bytes)?;
            let mut file = OpenOptions::new().write(true).create_new(true).open(abs)?;
            state.write_to(&mut file).map_err(|error| {
                WorkerError::Engine(format!("Saving MiniMax-H3 continuity failed: {error}"))
            })?;
            file.sync_all()?;
            Ok::<_, WorkerError>(())
        })
        .await
        .map_err(|error| crate::task_join_error("write H3 continuity", error))??;
        Ok(StagedH3Take {
            attachment,
            settings: self.settings,
            companion: StagedCompanionFile {
                staged_path,
                target_path,
            },
        })
    }
}

impl StagedH3Take {
    pub(super) fn attach(self, fact: &mut Value) -> WorkerResult<()> {
        let object = fact.as_object_mut().ok_or_else(|| {
            WorkerError::InvalidPayload("video asset fact must be a JSON object".to_owned())
        })?;
        let companions = object
            .entry(STAGED_COMPANIONS_KEY)
            .or_insert_with(|| Value::Array(Vec::new()))
            .as_array_mut()
            .ok_or_else(|| {
                WorkerError::InvalidPayload("staged companions must be an array".to_owned())
            })?;
        companions.push(serde_json::to_value(self.companion).map_err(WorkerError::Json)?);
        object.insert(
            H3_CONTINUITY_ATTACHMENT_KEY.to_owned(),
            serde_json::to_value(self.attachment).map_err(WorkerError::Json)?,
        );
        object.insert(H3_CONTINUITY_SETTINGS_KEY.to_owned(), self.settings);
        Ok(())
    }
}

fn check_state_disk(path: &Path, needed: u64) -> WorkerResult<()> {
    let available = sceneworks_core::disk::disk_free_bytes(path)?;
    if available < needed {
        return Err(WorkerError::InvalidPayload(format!(
            "Saving linked MiniMax-H3 state needs {needed} bytes of project disk space. Only {available} bytes are available."
        )));
    }
    Ok(())
}

fn state_rows_bytes(metadata: &H3CarryMetadata) -> gen_core::Result<u64> {
    Ok(metadata.value_counts()?.into_iter().sum::<usize>() as u64 * size_of::<f32>() as u64)
}

pub(super) fn run_memory_allowance(
    request: &gen_core::GenerationRequest,
    lane: sceneworks_core::video_request::VideoLane,
) -> gen_core::Result<Option<gen_core_h3::h3_continuity::H3CarryMemoryAllowance>> {
    use gen_core_h3::h3_plan::{H3BudgetDomainKey, H3EnvelopeSpec, H3RenderPlan};
    use sceneworks_core::video_request::VideoLane;

    if request
        .extensions
        .h3
        .as_ref()
        .is_none_or(|h3| h3.continuity.is_none())
    {
        return Ok(None);
    }
    let domain = match lane {
        VideoLane::Mlx => H3BudgetDomainKey::UnifiedMemory,
        VideoLane::Candle => H3BudgetDomainKey::DeviceVram,
    };
    let plan =
        H3RenderPlan::from_video_generation_request(request, domain, H3EnvelopeSpec::m5_24gib())?;
    Ok(plan.continuity_memory_allowance())
}

/// The live CUDA host probe already sees source tensors read before provider admission. Add
/// only the remaining native carry workspace to the ordinary host estimate.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn additional_cuda_host_bytes(
    request: &gen_core::GenerationRequest,
    carry_host_bytes: u64,
) -> gen_core::Result<u64> {
    let Some(h3) = request.extensions.h3.as_ref() else {
        return Ok(0);
    };
    let carry = h3.continuity.as_ref();
    let input = carry.and_then(|carry| carry.input.as_ref().map(|source| &source.state));
    let end = carry.and_then(|carry| carry.end.as_ref().map(|source| &source.state));
    let scene = h3
        .protection
        .as_ref()
        .and_then(|protection| match &protection.scene {
            H3SceneSource::Replace(state) => Some(state),
            _ => None,
        });
    let mut seen = std::collections::BTreeSet::new();
    let resident = [input, end, scene]
        .into_iter()
        .flatten()
        .filter(|state| seen.insert(state.digest()))
        .try_fold(0u64, |total, state| {
            state_rows_bytes(state.metadata()).map(|bytes| total.saturating_add(bytes))
        })?;
    Ok(carry_host_bytes.saturating_sub(resident))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation_lane::staging::{shared_stager, AttemptOutputStager};
    use crate::generation_lane::video_adapter::attach_staged_video_paths;
    use crate::video_jobs::wan::{take_video_request, VideoGenInput};
    use crate::video_jobs::{AudioTrack, RgbFrame};
    use gen_core::h3_continuity::{H3CarryBuffers, H3CarryGeometry, H3CarrySampling};
    use gen_core::H3Checkpoint;
    use serde_json::json;

    fn state(with_audio: bool) -> H3CarryState {
        state_with_tail(with_audio, 1.0)
    }

    fn state_with_tail(with_audio: bool, tail_value: f32) -> H3CarryState {
        let metadata = H3CarryMetadata {
            geometry: H3CarryGeometry {
                width: 32,
                height: 32,
                frames: 175,
                video_rows_per_latent: 1,
                video_features: 4,
                audio_channels: 2 * usize::from(with_audio),
                audio_features: 4 * usize::from(with_audio),
            },
            checkpoint: H3Checkpoint::Base,
            weights: [1; 32],
            start_frame: 0,
            tail_frames: 56,
            head_frames: None,
            parent: None,
            end_anchor: None,
            invocation: [2; 32],
            scene: None,
            sampling: H3CarrySampling {
                seed: 42,
                steps: 50,
                guidance: 1.0,
                shift: 12.0,
            },
        };
        let [origin, video, audio, _, _, _] = metadata.value_counts().unwrap();
        H3CarryState::new(
            metadata,
            H3CarryBuffers {
                origin: Arc::new(vec![0.5; origin]),
                video_tail: vec![tail_value; video],
                audio_tail: with_audio.then(|| vec![0.25; audio]),
                video_head: None,
                audio_head: None,
                scene_tail: None,
            },
        )
        .unwrap()
    }

    #[test]
    fn h3_join_reuses_native_absolute_sample_boundaries() {
        let mut input = H3CarryInput {
            state: state(true),
            overlap_frames: 39,
            regenerate_frames: 17,
            audio_hold_frames: 19,
        };
        let join = plan_join(&input, H3Checkpoint::Base, 192, 24).unwrap();
        assert_eq!(join.start_frame, 136);
        assert_eq!(join.video_join_frame, 158);
        assert_eq!(join.audio_join_frame, 155);
        assert_eq!(join.drop_previous_frames, 17);
        assert_eq!(join.drop_incoming_frames, 22);
        assert_eq!(join.net_added_frames, 153);
        assert_eq!(join.previous_audio_samples, Some([0, 206_667]));
        assert_eq!(join.incoming_audio_samples, Some([25_334, 256_000]));

        assert!(plan_join(&input, H3Checkpoint::Reference, 192, 24).is_err());
        input.overlap_frames = 73;
        assert!(plan_join(&input, H3Checkpoint::Base, 192, 24).is_err());

        input.state = state(false);
        input.overlap_frames = 39;
        assert!(plan_join(&input, H3Checkpoint::Base, 192, 24).is_err());
        input.audio_hold_frames = 0;
        let join = plan_join(&input, H3Checkpoint::Base, 192, 24).unwrap();
        assert_eq!(join.previous_audio_samples, Some([0, 0]));
        assert_eq!(join.previous_silence_samples, Some(181_333));
        assert_eq!(join.incoming_audio_samples, Some([0, 256_000]));
        assert_eq!(join.net_added_frames, 153);
    }

    #[test]
    fn h3_queued_source_rejects_a_valid_replacement_and_foreign_project() {
        let original = state(true);
        let replacement = state_with_tail(true, 0.0);
        let mut bytes = Vec::new();
        let mut replacement_bytes = Vec::new();
        original.write_to(&mut bytes).unwrap();
        replacement.write_to(&mut replacement_bytes).unwrap();
        assert_eq!(bytes.len(), replacement_bytes.len());

        let mut attachment = H3ContinuityAttachment {
            version: 1,
            digest: digest_string(&original),
            scene_origin_asset_id: "asset-h3".to_owned(),
            scene_source_asset_id: None,
            end_anchor_asset_id: None,
            replaces_asset_id: None,
            has_scene_tail: false,
            parent_asset_id: None,
            tail_frames: 56,
            head_frames: None,
            window_frames: 175,
            has_audio: true,
            join: None,
        };
        let queued = H3ContinuitySource {
            project_id: "project-h3".to_owned(),
            asset_id: "asset-h3".to_owned(),
            digest: attachment.digest.clone(),
            tail_frames: 56,
            window_frames: 175,
            has_audio: true,
            state_bytes: bytes.len() as u64,
            head_frames: None,
            has_scene_tail: Some(true),
            scene_origin_asset_id: None,
        };
        verify_queued_attachment(
            &queued,
            "project-h3",
            "asset-h3",
            &attachment,
            bytes.len() as u64,
        )
        .unwrap();
        assert!(verify_queued_attachment(
            &queued,
            "foreign-project",
            "asset-h3",
            &attachment,
            bytes.len() as u64
        )
        .is_err());
        assert!(verify_queued_attachment(
            &queued,
            "project-h3",
            "foreign-asset",
            &attachment,
            bytes.len() as u64
        )
        .is_err());

        let reopened = H3CarryState::read_from(replacement_bytes.as_slice()).unwrap();
        attachment.digest = digest_string(&reopened);
        verify_attachment(&reopened, &attachment).unwrap();
        assert!(verify_queued_attachment(
            &queued,
            "project-h3",
            "asset-h3",
            &attachment,
            replacement_bytes.len() as u64
        )
        .is_err());
    }

    #[tokio::test]
    async fn h3_legacy_v1_source_loads_with_unstamped_and_matching_tail_capability() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings::for_test(dir.path().join("data"));
        let store = ProjectStore::new(settings.data_dir.clone(), "test");
        let project = store.create_project("Legacy H3").unwrap();
        let source = state(true);
        let carry = Path::new(&project.path).join(h3_continuity_file_rel("legacy").unwrap());
        std::fs::create_dir_all(carry.parent().unwrap()).unwrap();
        source
            .write_to(std::fs::File::create(&carry).unwrap())
            .unwrap();
        store
            .persist_generated_asset(
                &project.id,
                "job-old",
                "set",
                &json!({
                    "assetId":"legacy","type":"video","displayName":"Legacy take",
                    "createdAt":"2026-12-17T00:00:00Z", "mediaPath":"assets/videos/set/legacy.mp4",
                    "h3Continuity":{
                        "version":1,"digest":digest_string(&source),"sceneOriginAssetId":"legacy",
                        "windowFrames":175,"tailFrames":56,"hasAudio":true
                    },
                }),
            )
            .unwrap();
        let mut wire = crate::test_api_stub::smoke_job(
            "queued-extend",
            "video_extend",
            Some(&project.id),
            None,
            "worker",
            "2026-12-17T00:00:00Z",
        );
        let mut binding = json!({
            "projectId":project.id,"assetId":"legacy","digest":digest_string(&source),
            "windowFrames":175,"tailFrames":56,"hasAudio":true,
            "stateBytes":std::fs::metadata(carry).unwrap().len()
        });
        let mut request = VideoRequest::from_payload(
            json!({"model":"minimax_h3","projectId":project.id})
                .as_object()
                .unwrap(),
        );
        (request.width, request.height) = (32, 32);
        for expected in [None, Some(true), Some(false)] {
            if let Some(value) = expected {
                binding["hasSceneTail"] = json!(value);
            }
            wire["payload"][H3_CONTINUITY_SOURCE_KEY] = binding.clone();
            let job: JobSnapshot = serde_json::from_value(wire.clone()).unwrap();
            let mut reader = H3TakeReader {
                settings: &settings,
                job: &job,
                request: &request,
                checkpoint: H3Checkpoint::Base,
                loaded: BTreeMap::new(),
            };
            let opened = reader.load(H3_CONTINUITY_SOURCE_KEY, "legacy").await;
            if expected == Some(false) {
                assert!(opened.is_err(), "a newly bound mismatch must refuse");
            } else {
                let (opened, attached) = opened.unwrap();
                assert_eq!(opened.digest(), source.digest());
                assert!(opened.scene_tail().is_none());
                assert!(attached.scene_tail_available());
            }
        }
    }

    #[test]
    fn h3_fresh_capture_keeps_clean_tail_through_gentle_before_strong() {
        let geometry = state(false).metadata().geometry;
        let capture = |input, end, protection, origin, row_value| {
            let slot = Arc::new(Mutex::new(None));
            let captured = Arc::clone(&slot);
            let mut request = gen_core::GenerationRequest {
                fps: Some(24),
                steps: Some(4),
                ..Default::default()
            };
            request.extensions.h3_mut().protection = Some(Box::new(protection));
            request.extensions.h3_mut().continuity = Some(H3Continuity {
                input,
                capture: Some(H3CarryCapture {
                    tail_frames: 56,
                    head_frames: Some(22),
                    sink: H3CarrySink::new(move |state| *captured.lock().unwrap() = Some(state)),
                }),
                end,
            });
            let mut plan = gen_core_h3::h3_continuity::prepare(
                &request,
                &geometry,
                H3Checkpoint::Base,
                [1; 32],
            )
            .unwrap()
            .unwrap();
            plan.record_sampling(42, 4, 1.0, 12.0);
            let layout = plan.capture_layout().unwrap();
            let features = geometry.video_features;
            let mut video_tail = vec![row_value; layout.video_tail.len() * features];
            if let Some(hold) = plan.end_video_hold() {
                let held_offset = hold.target.start.saturating_sub(layout.video_tail.start);
                video_tail[held_offset * features..].fill(0.875);
            }
            plan.build_publication_with_scene_tail(
                origin,
                video_tail,
                None,
                Some(vec![row_value; layout.video_head.len() * features]),
                None,
                layout.scene_tail_frame.map(|_| vec![row_value; features]),
            )
            .unwrap()
            .commit();
            let state: H3CarryState = slot.lock().unwrap().take().unwrap();
            state
        };
        let root = capture(None, None, fresh_scene_capture(), Some(vec![0.25; 4]), 0.5);
        assert_eq!(root.metadata().scene.as_ref().unwrap().source, None);
        assert_eq!(root.scene_tail(), Some([0.5; 4].as_slice()));
        let end_only = capture(
            None,
            Some(H3EndAnchor {
                state: root.clone(),
                frames: 22,
                audio_hold_frames: 0,
            }),
            fresh_scene_capture(),
            Some(vec![0.375; 4]),
            0.25,
        );
        assert_eq!(end_only.scene_tail(), Some([0.25; 4].as_slice()));
        assert_eq!(end_only.last_video_plane(), [0.875; 4]);
        let input = |state| H3CarryInput {
            state,
            overlap_frames: 22,
            regenerate_frames: 0,
            audio_hold_frames: 0,
        };
        let gentle = capture(
            Some(input(root.clone())),
            None,
            H3Protection {
                front: Some(H3SceneAnchor {
                    frame: H3SceneFrame::Origin,
                    start_step: 2,
                }),
                ..Default::default()
            },
            None,
            0.75,
        );
        assert_eq!(
            gentle.metadata().scene.as_ref().unwrap().source,
            Some(root.digest())
        );
        assert_eq!(gentle.scene_tail(), root.scene_tail());

        let mut request = gen_core::GenerationRequest {
            fps: Some(24),
            steps: Some(4),
            ..Default::default()
        };
        request.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            trailing: Some(H3SceneAnchor {
                frame: H3SceneFrame::Tail,
                start_step: 0,
            }),
            ..Default::default()
        }));
        request.extensions.h3_mut().continuity = Some(H3Continuity {
            input: Some(input(gentle)),
            ..Default::default()
        });
        let plan =
            gen_core_h3::h3_continuity::prepare(&request, &geometry, H3Checkpoint::Base, [1; 32])
                .unwrap()
                .unwrap();
        assert_eq!(plan.protection().unwrap().trailing(0), root.scene_tail());
    }

    #[tokio::test]
    async fn h3_capture_keeps_the_video_and_state_in_the_same_attempt() {
        let state = state(true);
        let received = Arc::new(Mutex::new(None));
        let sink_slot = Arc::clone(&received);
        let mut input = VideoGenInput {
            h3_continuity: Some(H3Continuity {
                capture: Some(H3CarryCapture {
                    tail_frames: 56,
                    head_frames: None,
                    sink: H3CarrySink::new(move |state| {
                        *sink_slot.lock().unwrap() = Some(state);
                    }),
                }),
                ..Default::default()
            }),
            ..VideoGenInput::default()
        };
        let native = take_video_request(&mut input, &gen_core::CancelFlag::new());
        assert!(input.h3_continuity.is_none());
        native
            .extensions
            .h3
            .unwrap()
            .continuity
            .unwrap()
            .capture
            .unwrap()
            .sink
            .emit(state.clone());

        let geometry = state.metadata().geometry;
        let samples = clock_boundary(geometry.frames as u64, MINIMAX_H3_AUDIO_SAMPLE_RATE).unwrap();
        let mut decoded = DecodedVideo {
            frames: (0..geometry.frames)
                .map(|_| RgbFrame {
                    width: geometry.width,
                    height: geometry.height,
                    pixels: Vec::new(),
                })
                .collect(),
            fps: H3_CONTINUITY_FPS,
            audio: Some(AudioTrack {
                samples: vec![0.0; samples as usize * geometry.audio_channels],
                sample_rate: MINIMAX_H3_AUDIO_SAMPLE_RATE,
                channels: geometry.audio_channels as u16,
            }),
            adapter_apply_reports: Vec::new(),
            veda_execution: None,
            step_cache: None,
            execution_report: None,
            memory_decision: None,
            h3_carry: None,
        };
        let sample = decoded.audio.as_mut().unwrap().samples.pop().unwrap();
        assert!(validate_capture(&state, &decoded, None).is_err());
        decoded.audio.as_mut().unwrap().samples.push(sample);
        let settings = json!({"captureTailFrames": 56});
        let prepared = PreparedH3Take {
            native_request: None,
            protection: None,
            received,
            lineage: H3TakeLineage::default(),
            settings: settings.clone(),
        };
        let (mut decoded, raw) = finish_capture(Some(prepared), decoded, json!({})).unwrap();
        assert_eq!(decoded.frames.len(), geometry.frames);
        assert_eq!(raw[H3_CONTINUITY_KEY], settings);
        let captured = decoded.h3_carry.take().unwrap();

        let project = tempfile::tempdir().unwrap();
        let stager = shared_stager(AttemptOutputStager::new(
            project.path().to_path_buf(),
            "job-h3",
            "attempt-h3",
            "worker-h3",
            "final-h3",
        ));
        let media = "assets/videos/genset/test.mp4";
        let (staged_media_rel, staged_media_abs) =
            stager.lock().unwrap().prepare_staged_target(media).unwrap();
        std::fs::write(&staged_media_abs, b"test video").unwrap();
        std::fs::write(
            staged_media_abs.with_extension("poster.jpg"),
            b"test poster",
        )
        .unwrap();
        let staged = captured.stage(&stager, "asset-h3").await.unwrap();
        let mut fact = json!({"assetId": "asset-h3", "mediaPath": media});
        attach_staged_video_paths(&mut fact, media, staged_media_rel, &staged_media_abs).unwrap();
        staged.attach(&mut fact).unwrap();
        stager
            .lock()
            .unwrap()
            .verify_and_hash_manifest(std::slice::from_ref(&fact))
            .unwrap();
        assert_eq!(fact[H3_CONTINUITY_SETTINGS_KEY], settings);
        let mut attachment: H3ContinuityAttachment =
            serde_json::from_value(fact[H3_CONTINUITY_ATTACHMENT_KEY].clone()).unwrap();
        assert_eq!(attachment.scene_origin_asset_id, "asset-h3");
        assert_eq!(attachment.parent_asset_id, None);
        assert_eq!(attachment.tail_frames, 56);

        let companions = fact[STAGED_COMPANIONS_KEY].as_array().unwrap();
        assert_eq!(companions.len(), 2);
        let public = project
            .path()
            .join(companions[1]["targetPath"].as_str().unwrap());
        assert!(!public.exists());
        let staged = project
            .path()
            .join(companions[1]["stagedPath"].as_str().unwrap());
        let reopened = H3CarryState::read_from(std::fs::File::open(&staged).unwrap()).unwrap();
        verify_attachment(&reopened, &attachment).unwrap();
        attachment.tail_frames = 39;
        assert!(verify_attachment(&reopened, &attachment).is_err());
        let continuation = H3CarryInput {
            state: reopened,
            overlap_frames: 39,
            regenerate_frames: 17,
            audio_hold_frames: 19,
        };
        let join = plan_join(&continuation, H3Checkpoint::Base, 192, 24).unwrap();
        assert_eq!(join.net_added_frames, 153);
        drop(stager);
        assert!(!staged.exists());
        assert!(!staged_media_abs.exists());
    }
}
