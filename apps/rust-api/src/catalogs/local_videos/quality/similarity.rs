use std::collections::{HashMap, HashSet};
use std::io;

use sceneworks_core::hashing::sha256_bytes;
use tokio_util::sync::CancellationToken;

use super::super::VideoShot;
use super::{check_running, Finding, Flag, ShotRecord};

pub(super) const SAMPLE_WIDTH: usize = 96;
pub(super) const SAMPLE_HEIGHT: usize = 64;
pub(super) const SAMPLE_BYTES: usize = SAMPLE_WIDTH * SAMPLE_HEIGHT;
pub(super) const SAMPLE_STRIDE: usize = 4;
const SHOT_SAMPLES: usize = 5;
// 12,288 frames × 6,144 bytes limits the retained per-source samples to 72 MiB.
const MAX_RETAINED_SAMPLES: usize = 12_288;
const MAX_GROUP_CANDIDATES: usize = 256;
const HASH_DISTANCE: u32 = 8;
// Nine bands guarantee that two 64-bit hashes at distance <= 8 share a band.
const HASH_BANDS: usize = HASH_DISTANCE as usize + 1;

pub(super) struct SamplePlan {
    pub(super) shots: Vec<Vec<usize>>,
    pub(super) indices: HashSet<usize>,
}

impl SamplePlan {
    pub(super) fn new(shots: &[ShotRecord], frame_count: usize) -> Self {
        let mut indices = HashSet::new();
        let shots = shots
            .iter()
            .map(|record| {
                let first = record.shot.start_frame.div_ceil(SAMPLE_STRIDE);
                let end = record
                    .shot
                    .end_frame
                    .min(frame_count)
                    .div_ceil(SAMPLE_STRIDE);
                let count = end.saturating_sub(first);
                let requested = count.min(SHOT_SAMPLES);
                if requested == 0 {
                    return Vec::new();
                }
                let frames = (0..requested)
                    .map(|step| {
                        let index = if requested == 1 {
                            0
                        } else {
                            (count - 1) * step / (requested - 1)
                        };
                        (first + index) * SAMPLE_STRIDE
                    })
                    .collect::<Vec<_>>();
                if indices.len() + frames.iter().filter(|&&i| !indices.contains(&i)).count()
                    > MAX_RETAINED_SAMPLES
                {
                    return Vec::new();
                }
                indices.extend(frames.iter().copied());
                frames
            })
            .collect();
        Self { shots, indices }
    }
}

#[derive(Clone, Copy)]
struct FrameSignature {
    hash: u64,
    luma: u8,
}

pub(super) struct Signature {
    frames: [FrameSignature; 3],
    duration_us: u64,
}

fn signature_frame(frame: &[u8]) -> Option<FrameSignature> {
    if frame.len() != SAMPLE_BYTES {
        return None;
    }
    let mut hash = 0;
    let mut low = u8::MAX;
    let mut high = 0;
    let mut sum = 0_u32;
    for row in 0..8 {
        let y = (2 * row + 1) * SAMPLE_HEIGHT / 16;
        let mut previous = 0;
        for column in 0..9 {
            let x = (2 * column + 1) * SAMPLE_WIDTH / 18;
            let pixel = frame[y * SAMPLE_WIDTH + x];
            low = low.min(pixel);
            high = high.max(pixel);
            sum += u32::from(pixel);
            if column > 0 {
                hash = (hash << 1) | u64::from(pixel > previous);
            }
            previous = pixel;
        }
    }
    // Flat frames share the same gradient hash. They offer no retake evidence.
    (high - low >= 18).then_some(FrameSignature {
        hash,
        luma: (sum / 72) as u8,
    })
}

pub(super) fn signature(shot: VideoShot, samples: &[&[u8]]) -> Option<Signature> {
    if samples.len() < 3 {
        return None;
    }
    Some(Signature {
        frames: [
            signature_frame(samples[0])?,
            signature_frame(samples[samples.len() / 2])?,
            signature_frame(samples[samples.len() - 1])?,
        ],
        duration_us: shot.end_us - shot.start_us,
    })
}

fn near_take(left: &Signature, right: &Signature) -> bool {
    let longest = left.duration_us.max(right.duration_us);
    left.duration_us.abs_diff(right.duration_us) <= (longest / 6).max(100_000)
        && left.frames.iter().zip(right.frames.iter()).all(|(a, b)| {
            a.luma.abs_diff(b.luma) <= 24 && (a.hash ^ b.hash).count_ones() <= HASH_DISTANCE
        })
}

fn bands(hash: u64) -> impl Iterator<Item = (usize, u8)> {
    (0..HASH_BANDS).map(move |index| {
        let mask = if index == 8 { 0xff } else { 0x7f };
        (index, (hash >> (index * 7)) as u8 & mask)
    })
}

pub(super) fn group_retakes(
    findings: &mut [Finding],
    cancellation: &CancellationToken,
) -> io::Result<()> {
    let mut ordered = (0..findings.len()).collect::<Vec<_>>();
    ordered.sort_unstable_by(|left, right| findings[*left].id.cmp(&findings[*right].id));
    let mut buckets = HashMap::<(usize, u8), Vec<usize>>::new();
    for index in ordered {
        check_running(cancellation)?;
        if matches!(
            findings[index].report.state,
            super::EvidenceState::Unavailable
        ) {
            continue;
        }
        let Some(signature) = findings[index].signature.as_ref() else {
            findings[index].report.set(
                Flag::RepeatedTake,
                None,
                "Too few distinctive sampled frames to compare takes.",
            );
            continue;
        };
        let mut candidates = HashSet::new();
        'candidates: for band in bands(signature.frames[1].hash) {
            if let Some(indices) = buckets.get(&band) {
                for candidate in indices {
                    candidates.insert(*candidate);
                    if candidates.len() > MAX_GROUP_CANDIDATES {
                        break 'candidates;
                    }
                }
            }
        }
        if candidates.len() > MAX_GROUP_CANDIDATES {
            findings[index].report.set(
                Flag::RepeatedTake,
                None,
                "Too many similar candidates to group this shot reliably.",
            );
            continue;
        }
        let representative = candidates
            .into_iter()
            .filter(|candidate| {
                findings[*candidate]
                    .signature
                    .as_ref()
                    .is_some_and(|previous| near_take(signature, previous))
            })
            .min_by(|left, right| findings[*left].id.cmp(&findings[*right].id));
        if let Some(representative) = representative {
            let group = sha256_bytes(findings[representative].id.as_bytes());
            for member in [index, representative] {
                findings[member].report.retake_group = Some(group.clone());
                findings[member]
                    .report
                    .set(Flag::RepeatedTake, Some(true), "");
            }
        } else {
            let middle = signature.frames[1].hash;
            findings[index]
                .report
                .set(Flag::RepeatedTake, Some(false), "");
            for band in bands(middle) {
                buckets.entry(band).or_default().push(index);
            }
        }
    }
    Ok(())
}

/// An advisory overlay detector based on registered fine edges. A localized
/// cluster must remain at the same coordinates and polarity while pixels
/// outside it change. This catches burned-in captions and small logos without
/// treating a static shot or moving scene lettering as persistent text.
pub(super) fn persistent_overlay(frames: &[&[u8]]) -> Option<bool> {
    if frames.len() < 3 || frames.iter().any(|frame| frame.len() != SAMPLE_BYTES) {
        return None;
    }
    let regions = [
        (9, 39, 87, 61), // subtitle band, including lower third graphics
        (2, 2, 28, 20),  // corner marks
        (68, 2, 94, 20),
        (2, 44, 28, 62),
        (68, 44, 94, 62),
    ];
    let mut motion_measured = false;
    for (left, top, right, bottom) in regions {
        let mut moving = 0;
        let mut outside = 0;
        for y in (0..SAMPLE_HEIGHT).step_by(3) {
            for x in (0..SAMPLE_WIDTH).step_by(3) {
                if (left..right).contains(&x) && (top..bottom).contains(&y) {
                    continue;
                }
                let i = y * SAMPLE_WIDTH + x;
                let (minimum, maximum) = frames.iter().fold((u8::MAX, 0), |(min, max), frame| {
                    (min.min(frame[i]), max.max(frame[i]))
                });
                moving += usize::from(maximum - minimum >= 22);
                outside += 1;
            }
        }
        if moving * 100 < outside * 12 {
            continue;
        }
        motion_measured = true;

        let polarity = |frame: &[u8], i: usize| {
            let value = i16::from(frame[i]) * 4;
            let neighbor = i16::from(frame[i - 1])
                + i16::from(frame[i + 1])
                + i16::from(frame[i - SAMPLE_WIDTH])
                + i16::from(frame[i + SAMPLE_WIDTH]);
            let contrast = value - neighbor;
            if contrast >= 128 {
                1
            } else if contrast <= -128 {
                -1
            } else {
                0
            }
        };
        let mut strongest_cluster = 0;
        // Require several nearby fine edges so a single fixed border does not
        // produce a flag. Search overlapping tiles to avoid grid-alignment bias.
        for row in (top..bottom - 5).step_by(3) {
            for col in (left..right - 11).step_by(6) {
                let mut bright = 0;
                let mut dark = 0;
                for y in row..row + 6 {
                    for x in col..col + 12 {
                        let i = y * SAMPLE_WIDTH + x;
                        let sign = polarity(frames[0], i);
                        if sign != 0
                            && frames
                                .iter()
                                .filter(|sample| polarity(sample, i) == sign)
                                .count()
                                == frames.len()
                        {
                            bright += usize::from(sign == 1);
                            dark += usize::from(sign == -1);
                        }
                    }
                }
                if bright >= 4 && dark >= 4 {
                    strongest_cluster = strongest_cluster.max(bright + dark);
                }
            }
        }
        if strongest_cluster >= 13 {
            return Some(true);
        }
    }
    // A static background makes an overlay observationally indistinguishable
    // from real scene detail. Keep the corresponding measurement unavailable.
    motion_measured.then_some(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moving_frame(seed: u32) -> Vec<u8> {
        let mut state = seed;
        (0..SAMPLE_BYTES)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 25) as u8
            })
            .collect()
    }

    fn add_glyph_pattern(image: &mut [u8]) {
        for y in 45..51 {
            for x in 40..58 {
                image[y * SAMPLE_WIDTH + x] = if (x + y) % 2 == 0 { 0 } else { 255 };
            }
        }
    }

    #[test]
    fn overlay_requires_persistent_edges_and_moving_surroundings() {
        let clean = [1, 2, 3, 4, 5].map(moving_frame);
        assert_eq!(
            persistent_overlay(&clean.iter().map(Vec::as_slice).collect::<Vec<_>>()),
            Some(false)
        );
        let still = [&clean[0][..]; 4];
        assert_eq!(persistent_overlay(&still), None);
        let mut marked = clean;
        for image in &mut marked {
            add_glyph_pattern(image);
        }
        assert_eq!(
            persistent_overlay(&marked.iter().map(Vec::as_slice).collect::<Vec<_>>()),
            Some(true)
        );
    }

    #[test]
    fn retakes_form_stable_groups_without_chaining_or_blank_matches() {
        let original = [23, 42, 91].map(moving_frame);
        let altered = original
            .clone()
            .map(|frame| frame.iter().map(|value| value + 4).collect::<Vec<_>>());
        let unrelated = [19, 22, 81].map(moving_frame);
        let shot = VideoShot {
            start_us: 0,
            end_us: 1_000_000,
            start_frame: 0,
            end_frame: 24,
            frame_count: 24,
            duration_us: 1_000_000,
            manual: false,
        };
        let blank = vec![235; SAMPLE_BYTES];
        let frames =
            [&original, &altered, &unrelated].map(|array| array.each_ref().map(Vec::as_slice));
        let findings = [
            signature(shot, &frames[0]),
            signature(shot, &frames[1]),
            signature(shot, &frames[2]),
            signature(shot, &[blank.as_slice(); 3]),
        ];
        let mut findings = findings
            .into_iter()
            .enumerate()
            .map(|(index, signature)| Finding {
                id: index.to_string(),
                fingerprint: None,
                report: super::super::Report::new(),
                signature,
            })
            .collect::<Vec<_>>();
        group_retakes(&mut findings, &CancellationToken::new()).unwrap();
        assert!(findings[0].report.retake_group.is_some());
        assert_eq!(
            findings[0].report.retake_group,
            findings[1].report.retake_group
        );
        assert_eq!(
            findings[2].report.flags.get(&Flag::RepeatedTake),
            Some(&false)
        );
        assert!(findings[3]
            .report
            .unavailable
            .contains_key(&Flag::RepeatedTake));
    }
}
