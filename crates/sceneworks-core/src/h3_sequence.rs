//! Exact picture and audio intervals for a path of linked takes.

use std::collections::BTreeSet;

use gen_core::h3_continuity::{clock_boundary, H3_CONTINUITY_FPS};

use crate::video_request::MINIMAX_H3_LEGAL_FRAME_COUNTS;
use serde::{Deserialize, Serialize};

use crate::project_store::{H3ContinuityJoin, LinkedVideoFamily};

pub const H3_SEQUENCE_KEY: &str = "h3Sequence";
pub const H3_SEQUENCE_TIP_KEY: &str = "h3SequenceTipAssetId";
pub const H3_SEQUENCE_AUDIO_HZ: u32 = 32_000;
pub const LTX_SEQUENCE_KEY: &str = "ltxSequence";
pub const LTX_SEQUENCE_TIP_KEY: &str = "ltxSequenceTipAssetId";
pub const LTX_SEQUENCE_AUDIO_HZ: u32 = 48_000;

/// Resolve the family from the server-authored linked sequence on the timeline job.
pub fn linked_sequence_family(job: &crate::contracts::JobSnapshot) -> Option<LinkedVideoFamily> {
    if job.job_type != crate::contracts::JobType::TimelineExport {
        return None;
    }
    if job.payload.contains_key(H3_SEQUENCE_KEY) {
        Some(LinkedVideoFamily::H3)
    } else if job.payload.contains_key(LTX_SEQUENCE_KEY) {
        Some(LinkedVideoFamily::Ltx23)
    } else {
        None
    }
}

/// Linked exports use the timeline worker and publish from attempt staging.
pub fn is_linked_sequence_export(job: &crate::contracts::JobSnapshot) -> bool {
    linked_sequence_family(job).is_some()
}

/// Only the exact frozen native sequence enters the terminal publication outbox.
pub(crate) fn validate_linked_sequence_output(
    job: &crate::contracts::JobSnapshot,
    status: &crate::contracts::JobStatus,
    result: Option<&crate::contracts::JsonObject>,
) -> Result<(), String> {
    use crate::contracts::JobStatus;
    use serde_json::Value;

    let Some(family) = linked_sequence_family(job) else {
        return Ok(());
    };
    let (key, tip_key, sample_rate, label) = match family {
        LinkedVideoFamily::H3 => (
            H3_SEQUENCE_KEY,
            H3_SEQUENCE_TIP_KEY,
            H3_SEQUENCE_AUDIO_HZ,
            "H3",
        ),
        LinkedVideoFamily::Ltx23 => (
            LTX_SEQUENCE_KEY,
            LTX_SEQUENCE_TIP_KEY,
            LTX_SEQUENCE_AUDIO_HZ,
            "LTX",
        ),
    };
    let wire = &job.payload[key];
    let writes = result
        .and_then(|result| result.get("assetWrites"))
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    if status != &JobStatus::Completed {
        return if writes.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "A linked {label} sequence publishes only after the complete render."
            ))
        };
    }
    let invalid = || format!("The staged {label} sequence does not match its authorized export.");
    let [fact] = writes else {
        return Err(invalid());
    };
    let plan: H3SequencePlan = serde_json::from_value(wire.clone()).map_err(|_| invalid())?;
    let render =
        crate::project_store::linked_render_movie_path(fact, family).map_err(|_| invalid())?;
    let number = |key| fact.get(key).and_then(Value::as_u64);
    let reported = |key| result.and_then(|result| result.get(key));
    let ids = Value::Array(
        plan.takes
            .iter()
            .map(|segment| Value::String(segment.take.asset_id.clone()))
            .collect(),
    );
    if plan.audio_sample_rate != sample_rate
        || fact.get("type").and_then(Value::as_str) != Some("render")
        || reported("renderPath").and_then(Value::as_str) != Some(render.as_str())
        || reported("sequenceTipAssetId") != job.payload.get(tip_key)
        || reported("frameCount").and_then(Value::as_u64) != Some(plan.frame_count)
        || reported("audioSampleCount").and_then(Value::as_u64) != Some(plan.audio_sample_count)
        || number("encodedFrameCount") != Some(plan.frame_count)
        || number("width") != Some(u64::from(plan.width))
        || number("height") != Some(u64::from(plan.height))
        || !number("byteSize").is_some_and(|bytes| bytes > 0)
        || fact.get("encodedFps").and_then(Value::as_f64) != Some(f64::from(plan.fps))
        || fact.get("hasAudio").and_then(Value::as_bool) != Some(plan.has_audio)
        || fact.get("sourceClipAssetIds") != Some(&ids)
        || !fact
            .get(crate::attempt_staging::STAGED_MEDIA_PATH_KEY)
            .is_some_and(Value::is_string)
    {
        return Err(invalid());
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct H3SequenceTake {
    pub asset_id: String,
    /// Frozen on export requests. Preview plans omit the media digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_sha256: Option<String>,
    pub width: u32,
    pub height: u32,
    pub window_frames: usize,
    pub has_audio: bool,
    pub join: Option<H3ContinuityJoin>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct H3SequenceSegment {
    #[serde(flatten)]
    pub take: H3SequenceTake,
    /// Absolute frame number of the first frame in the untrimmed source window.
    pub start_frame: u64,
    /// Half-open picture range local to this source window.
    pub video_frames: [u64; 2],
    /// Half-open PCM range local to this source window, including any silent span.
    pub audio_samples: [u64; 2],
    /// Half-open absolute PCM range over which to blend the previous and current takes.
    pub audio_feather: Option<[u64; 2]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct H3SequencePlan {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub audio_sample_rate: u32,
    pub frame_count: u64,
    pub audio_sample_count: u64,
    pub audio_feather_samples: u32,
    pub has_audio: bool,
    pub takes: Vec<H3SequenceSegment>,
}

struct Window {
    start: u64,
    end: u64,
    sample_start: u64,
    sample_end: u64,
    picture_cut: u64,
    audio_cut: u64,
}

impl H3SequencePlan {
    pub fn build(takes: Vec<H3SequenceTake>, audio_feather_samples: u32) -> Result<Self, String> {
        Self::build_at_clock(
            takes,
            H3_CONTINUITY_FPS,
            H3_SEQUENCE_AUDIO_HZ,
            audio_feather_samples,
        )
    }

    pub fn build_ltx(
        takes: Vec<H3SequenceTake>,
        fps: u32,
        audio_feather_samples: u32,
    ) -> Result<Self, String> {
        Self::build_at_clock(takes, fps, LTX_SEQUENCE_AUDIO_HZ, audio_feather_samples)
    }

    pub fn sample_boundary(&self, frame: u64) -> Result<u64, String> {
        sequence_sample(frame, self.fps, self.audio_sample_rate)
    }

    fn build_at_clock(
        takes: Vec<H3SequenceTake>,
        fps: u32,
        audio_sample_rate: u32,
        audio_feather_samples: u32,
    ) -> Result<Self, String> {
        let first = takes.first().ok_or("Select a linked take to export.")?;
        let (width, height) = (first.width, first.height);
        let mut ids = BTreeSet::new();
        let mut windows: Vec<Window> = Vec::with_capacity(takes.len());
        for take in &takes {
            if !ids.insert(take.asset_id.as_str()) {
                return Err("A take appears more than once on the selected path.".to_owned());
            }
            if (take.width, take.height) != (width, height) || width == 0 || height == 0 {
                return Err("The selected takes must share the same frame size.".to_owned());
            }
            let valid_frames = if audio_sample_rate == H3_SEQUENCE_AUDIO_HZ {
                u32::try_from(take.window_frames)
                    .ok()
                    .is_some_and(|n| MINIMAX_H3_LEGAL_FRAME_COUNTS.contains(&n))
            } else {
                take.window_frames <= gen_core::ltx_continuity::LTX_CARRY_MAX_FRAMES as usize
                    && gen_core::ltx_continuity::video_rows(take.window_frames).is_ok()
            };
            if !valid_frames {
                return Err("A take has an invalid native frame count.".to_owned());
            }
            let start = take.join.as_ref().map_or(0, |join| join.start_frame);
            let end = start
                .checked_add(take.window_frames as u64)
                .ok_or("The frame timeline is too long.")?;
            let sample_start = sequence_sample(start, fps, audio_sample_rate)?;
            let sample_end = sequence_sample(end, fps, audio_sample_rate)?;
            let (picture_cut, audio_cut) = match (windows.last(), &take.join) {
                (None, None) => (0, 0),
                (Some(previous), Some(join))
                    if start > previous.start && start < previous.end && end > previous.end =>
                {
                    let picture_cut = join.video_join_frame;
                    let audio_frame = join.audio_join_frame;
                    if picture_cut < start
                        || picture_cut > previous.end
                        || audio_frame < start
                        || audio_frame > previous.end
                        || picture_cut - start != join.drop_incoming_frames as u64
                        || previous.end - picture_cut != join.drop_previous_frames as u64
                        || end - previous.end != join.net_added_frames as u64
                    {
                        return Err("A saved take has inconsistent join frames.".to_owned());
                    }
                    let audio_cut = sequence_sample(audio_frame, fps, audio_sample_rate)?;
                    let previous_has_audio = takes[windows.len() - 1].has_audio;
                    let previous_span = audio_cut - previous.sample_start;
                    let previous_samples = if previous_has_audio {
                        [0, previous_span]
                    } else {
                        [0, 0]
                    };
                    if join.previous_audio_samples != Some(previous_samples)
                        || join.incoming_audio_samples
                            != take
                                .has_audio
                                .then_some([audio_cut - sample_start, sample_end - sample_start])
                        || join.previous_silence_samples.unwrap_or(0)
                            != if previous_has_audio { 0 } else { previous_span }
                    {
                        return Err("A saved take has inconsistent join audio.".to_owned());
                    }
                    (picture_cut, audio_cut)
                }
                _ => {
                    return Err(
                        "The selected path is missing its original take or a verified join."
                            .to_owned(),
                    )
                }
            };
            windows.push(Window {
                start,
                end,
                sample_start,
                sample_end,
                picture_cut,
                audio_cut,
            });
        }
        let last = windows
            .last()
            .expect("the path starts with its original take");
        let frame_count = last.end;
        let audio_sample_count = last.sample_end;
        let has_audio = takes.iter().any(|take| take.has_audio);
        let mut segments = Vec::with_capacity(takes.len());
        let (mut picture_end, mut audio_end) = (frame_count, audio_sample_count);
        // A later cut may reach behind an earlier cut. Apply the latest cutoff to the whole
        // assembled prefix, leaving any superseded spans empty independently for picture and audio.
        for (take, window) in takes.into_iter().zip(&windows).rev() {
            let picture_keep = [window.picture_cut, picture_end.max(window.picture_cut)];
            let audio_keep = [window.audio_cut, audio_end.max(window.audio_cut)];
            segments.push(H3SequenceSegment {
                take,
                start_frame: window.start,
                video_frames: picture_keep.map(|frame| frame - window.start),
                audio_samples: audio_keep.map(|sample| sample - window.sample_start),
                audio_feather: None,
            });
            picture_end = picture_end.min(window.picture_cut);
            audio_end = audio_end.min(window.audio_cut);
        }
        segments.reverse();

        let mut previous = None;
        let mut last_feather_end = 0;
        for (segment, window) in segments.iter_mut().zip(&windows) {
            if segment.audio_samples[0] == segment.audio_samples[1] {
                continue;
            }
            if let Some(previous) = previous {
                let cut = window.audio_cut;
                let end = window.sample_start + segment.audio_samples[1];
                segment.audio_feather = feather_range(
                    previous,
                    window,
                    end,
                    last_feather_end,
                    audio_feather_samples,
                );
                last_feather_end = segment.audio_feather.map_or(cut, |range| range[1]);
            }
            previous = Some(window);
        }
        Ok(Self {
            width,
            height,
            fps,
            audio_sample_rate,
            frame_count,
            audio_sample_count,
            audio_feather_samples,
            has_audio,
            takes: segments,
        })
    }
}

/// Native absolute sample clock. Every range subtracts two rounded boundaries so joins telescope.
fn sequence_sample(frame: u64, fps: u32, sample_rate: u32) -> Result<u64, String> {
    match (fps, sample_rate) {
        (H3_CONTINUITY_FPS, H3_SEQUENCE_AUDIO_HZ) => h3_sequence_sample(frame),
        (_, LTX_SEQUENCE_AUDIO_HZ) => {
            gen_core::ltx_continuity::pcm_boundary(frame, fps, sample_rate)
                .map_err(|error| error.to_string())
        }
        _ => Err("Unrecognized linked video sample clock.".to_owned()),
    }
}

pub fn h3_sequence_sample(frame: u64) -> Result<u64, String> {
    clock_boundary(frame, H3_SEQUENCE_AUDIO_HZ).map_err(|error| error.to_string())
}

fn feather_range(
    previous: &Window,
    current: &Window,
    audio_end: u64,
    last_feather_end: u64,
    requested: u32,
) -> Option<[u64; 2]> {
    let cut = current.audio_cut;
    // A feather must use samples covered by both actual contributors and may not overlap a
    // previously chosen feather. Use one-sided coverage at a boundary such as zero audio hold.
    let lower = current
        .sample_start
        .max(previous.audio_cut)
        .max(last_feather_end);
    let upper = previous.sample_end.min(audio_end);
    let before = cut.saturating_sub(lower);
    let after = upper.saturating_sub(cut);
    let width = u64::from(requested).min(before + after);
    let left = (width / 2).min(before).max(width.saturating_sub(after));
    (width > 1).then_some([cut - left, cut + width - left])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn take(id: &str, frames: usize, audio: bool) -> H3SequenceTake {
        H3SequenceTake {
            asset_id: id.to_owned(),
            media_sha256: None,
            width: 32,
            height: 32,
            window_frames: frames,
            has_audio: audio,
            join: None,
        }
    }

    fn link(
        previous: &H3SequenceTake,
        child: &mut H3SequenceTake,
        overlap: usize,
        regenerate: usize,
        audio_hold: usize,
    ) {
        let old_start = previous.join.as_ref().map_or(0, |join| join.start_frame);
        let start = old_start + (previous.window_frames - overlap) as u64;
        let audio = start + audio_hold as u64;
        let samples = |frame| h3_sequence_sample(frame).unwrap();
        let previous_span = samples(audio) - samples(old_start);
        child.join = Some(H3ContinuityJoin {
            start_frame: start,
            video_join_frame: start + (overlap - regenerate) as u64,
            audio_join_frame: audio,
            drop_previous_frames: regenerate,
            drop_incoming_frames: overlap - regenerate,
            net_added_frames: child.window_frames - overlap,
            previous_audio_samples: Some([0, if previous.has_audio { previous_span } else { 0 }]),
            incoming_audio_samples: Some([
                samples(audio) - samples(start),
                samples(start + child.window_frames as u64) - samples(start),
            ]),
            previous_silence_samples: (!previous.has_audio).then_some(previous_span),
        });
    }

    #[test]
    fn linked_h3_crossing_joins_trim_the_surviving_prefix() {
        let first = take("first", 175, false);
        let mut second = take("second", 141, true);
        let mut third = take("third", 175, true);
        link(&first, &mut second, 39, 0, 39);
        link(&second, &mut third, 124, 119, 0);
        let plan =
            H3SequencePlan::build(vec![first.clone(), second.clone(), third.clone()], 64).unwrap();
        assert_eq!(plan.frame_count, 328);
        assert_eq!(plan.audio_sample_count, 437_333);
        assert_eq!(plan.takes[0].video_frames, [0, 158]);
        assert_eq!(plan.takes[1].video_frames, [39, 39]);
        assert_eq!(plan.takes[2].video_frames, [5, 175]);
        assert_eq!(plan.takes[0].audio_samples, [0, 204_000]);
        assert_eq!(
            plan.takes[1].audio_samples[0],
            plan.takes[1].audio_samples[1]
        );
        assert_eq!(plan.takes[2].audio_samples, [0, 233_333]);
        assert_eq!(plan.takes[2].audio_feather, Some([204_000, 204_064]));

        // Holding more sound keeps some of the second take even though its picture is superseded.
        link(&second, &mut third, 124, 119, 39);
        let plan = H3SequencePlan::build(vec![first, second, third], 64).unwrap();
        assert_eq!(plan.takes[1].video_frames, [39, 39]);
        assert_eq!(
            plan.takes[1].audio_samples[1] - plan.takes[1].audio_samples[0],
            22_667
        );
        assert_eq!(plan.frame_count, 328);
        assert_eq!(plan.audio_sample_count, 437_333);
    }

    #[test]
    fn linked_h3_checks_saved_audio_against_the_absolute_clock() {
        let first = take("first", 175, true);
        let mut second = take("second", 192, true);
        link(&first, &mut second, 39, 17, 19);
        let plan = H3SequencePlan::build(vec![first.clone(), second.clone()], 640).unwrap();
        assert_eq!(plan.frame_count, 328);
        assert_eq!(plan.takes[1].audio_samples, [25_334, 256_000]);
        assert_eq!(plan.takes[1].audio_feather, Some([206_347, 206_987]));
        second.join.as_mut().unwrap().incoming_audio_samples = Some([25_333, 256_000]);
        assert!(H3SequencePlan::build(vec![first, second], 640).is_err());
    }
}

#[cfg(test)]
mod ltx_tests {
    use super::*;

    fn take(id: &str, has_audio: bool, join: Option<H3ContinuityJoin>) -> H3SequenceTake {
        H3SequenceTake {
            asset_id: id.to_owned(),
            media_sha256: None,
            width: 768,
            height: 512,
            window_frames: 65,
            has_audio,
            join,
        }
    }

    fn join(start: u64, previous: bool, incoming: bool, hold: u64) -> H3ContinuityJoin {
        const SAMPLES_PER_FRAME: u64 = 1920;
        let previous_samples = (40 + hold) * SAMPLES_PER_FRAME;
        H3ContinuityJoin {
            start_frame: start,
            video_join_frame: start + 17,
            audio_join_frame: start + hold,
            drop_previous_frames: 8,
            drop_incoming_frames: 17,
            net_added_frames: 40,
            previous_audio_samples: Some([0, if previous { previous_samples } else { 0 }]),
            previous_silence_samples: (!previous).then_some(previous_samples),
            incoming_audio_samples: incoming
                .then_some([hold * SAMPLES_PER_FRAME, 65 * SAMPLES_PER_FRAME]),
        }
    }

    #[test]
    fn ltx_sequence_uses_native_sample_clock_and_separate_joins() {
        let plan = H3SequencePlan::build_ltx(
            vec![
                take("start", true, None),
                take("child", true, Some(join(40, true, true, 12))),
            ],
            25,
            480,
        )
        .unwrap();
        assert_eq!((plan.fps, plan.audio_sample_rate), (25, 48_000));
        assert_eq!((plan.frame_count, plan.audio_sample_count), (105, 201_600));
        assert_eq!(plan.takes[0].video_frames, [0, 57]);
        assert_eq!(plan.takes[0].audio_samples, [0, 99_840]);
        assert_eq!(plan.takes[1].video_frames, [17, 65]);
        assert_eq!(plan.takes[1].audio_samples, [23_040, 124_800]);
        assert!(plan.takes[1].audio_feather.is_some());
        assert_eq!(plan.sample_boundary(52).unwrap(), 99_840);
    }

    #[test]
    fn ltx_sequence_preserves_silence_on_both_sides_of_audible_media() {
        let mut takes = vec![
            take("muted-start", false, None),
            take("audible", true, Some(join(40, false, true, 0))),
            take("muted-end", false, Some(join(80, true, false, 0))),
        ];
        let plan = H3SequencePlan::build_ltx(takes.clone(), 25, 0).unwrap();
        assert!(plan.has_audio);
        assert_eq!((plan.frame_count, plan.audio_sample_count), (145, 278_400));
        assert_eq!(
            plan.takes
                .iter()
                .map(|segment| segment.audio_samples)
                .collect::<Vec<_>>(),
            [[0, 76_800], [0, 76_800], [0, 124_800]]
        );
        takes[1].join.as_mut().unwrap().previous_silence_samples = Some(100);
        assert!(H3SequencePlan::build_ltx(takes, 25, 0).is_err());
    }
}
