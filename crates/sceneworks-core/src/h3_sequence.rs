//! Exact picture and audio intervals for an ordered path of linked MiniMax-H3 takes.

use std::collections::BTreeSet;

use gen_core::h3_continuity::{clock_boundary, H3_CONTINUITY_FPS};
use serde::{Deserialize, Serialize};

use crate::project_store::H3ContinuityJoin;

pub const H3_SEQUENCE_KEY: &str = "h3Sequence";
pub const H3_SEQUENCE_AUDIO_HZ: u32 = 32_000;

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
            let start = take.join.as_ref().map_or(0, |join| join.start_frame);
            let end = start
                .checked_add(take.window_frames as u64)
                .ok_or("The frame timeline is too long.")?;
            let sample_start = h3_sequence_sample(start)?;
            let sample_end = h3_sequence_sample(end)?;
            let (picture_cut, audio_cut) = match (windows.last(), &take.join) {
                (None, None) if take.window_frames != 0 => (0, 0),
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
                    let audio_cut = h3_sequence_sample(audio_frame)?;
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
        for (index, (take, window)) in takes.into_iter().zip(&windows).enumerate() {
            let next = windows.get(index + 1);
            let picture_end = next.map_or(window.end, |next| next.picture_cut);
            let audio_end = next.map_or(window.sample_end, |next| next.audio_cut);
            if picture_end < window.picture_cut
                || picture_end > window.end
                || audio_end < window.audio_cut
                || audio_end > window.sample_end
            {
                return Err("The selected path has crossing joins. Choose less retained context or a different branch.".to_owned());
            }
            let audio_feather = index.checked_sub(1).and_then(|prev| {
                feather_range(&windows[prev], window, audio_end, audio_feather_samples)
            });
            segments.push(H3SequenceSegment {
                take,
                start_frame: window.start,
                video_frames: [
                    window.picture_cut - window.start,
                    picture_end - window.start,
                ],
                audio_samples: [
                    window.audio_cut - window.sample_start,
                    audio_end - window.sample_start,
                ],
                audio_feather,
            });
        }
        Ok(Self {
            width,
            height,
            fps: H3_CONTINUITY_FPS,
            audio_sample_rate: H3_SEQUENCE_AUDIO_HZ,
            frame_count,
            audio_sample_count,
            audio_feather_samples,
            has_audio,
            takes: segments,
        })
    }
}

/// Native absolute sample clock. Every range subtracts two rounded boundaries so joins telescope.
pub fn h3_sequence_sample(frame: u64) -> Result<u64, String> {
    clock_boundary(frame, H3_SEQUENCE_AUDIO_HZ).map_err(|error| error.to_string())
}

fn feather_range(
    previous: &Window,
    current: &Window,
    audio_end: u64,
    requested: u32,
) -> Option<[u64; 2]> {
    let cut = current.audio_cut;
    // Keep different join feathers disjoint. Use the rest of the shared source overlap when the
    // cut is at one edge, including a zero audio hold.
    let before = (cut - current.sample_start).min((cut - previous.audio_cut) / 2);
    let after = (previous.sample_end - cut).min((audio_end - cut) / 2);
    let width = u64::from(requested).min(before + after);
    let left = (width / 2).min(before).max(width.saturating_sub(after));
    (width > 1).then_some([cut - left, cut + width - left])
}
