//! Bound the decoded RGB retained by native LTX-2.3 guides before opening media.

use serde_json::Value;

use crate::contracts::JsonObject;

/// Private project metadata for the ordered `sourceClipAssetIds` list.
pub const LTX_GUIDE_FRAME_COUNTS_KEY: &str = "ltxGuideFrameCounts";

/// Include one sentinel frame so the decoder can detect a clip exceeding its bound.
pub fn ltx_guide_decode_limit(
    physical_frames: u32,
    frame_count: Option<u32>,
) -> Result<u32, String> {
    if physical_frames == 0 || frame_count == Some(0) {
        return Err("An LTX-2.3 guide requires a nonempty physical window and clip.".into());
    }
    let frames = frame_count.unwrap_or(physical_frames);
    if frames > physical_frames {
        return Err(format!(
            "The selected LTX-2.3 guide exceeds the {physical_frames}-frame physical window. Trim it or choose another clip."
        ));
    }
    frames
        .checked_add(1)
        .ok_or_else(|| "The LTX-2.3 guide frame count exceeds the decoder limit.".into())
}

pub fn ltx_guide_host_bytes(
    width: u32,
    height: u32,
    physical_frames: u32,
    frame_counts: &[Option<u32>],
) -> Result<u64, String> {
    if frame_counts.is_empty() {
        return Ok(0);
    }
    if width == 0 || height == 0 {
        return Err("LTX-2.3 guide memory requires a nonempty canvas.".into());
    }
    let overflow =
        || "The selected LTX-2.3 guides exceed the supported host memory size.".to_owned();
    let total_frames = frame_counts.iter().try_fold(0u64, |total, &count| {
        total
            .checked_add(u64::from(ltx_guide_decode_limit(physical_frames, count)?))
            .ok_or_else(overflow)
    })?;
    u64::from(width)
        .checked_mul(u64::from(height))
        // RGB24 guides are held on the request and can be copied during native conditioning.
        .and_then(|pixels| pixels.checked_mul(3 * 2))
        .and_then(|bytes_per_frame| bytes_per_frame.checked_mul(total_frames))
        .ok_or_else(overflow)
}

pub fn ltx_guide_host_bytes_from_payload(
    width: u32,
    height: u32,
    physical_frames: u32,
    payload: &JsonObject,
) -> Result<u64, String> {
    let count = payload
        .get("sourceClipAssetIds")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    if count == 0 {
        return Ok(0);
    }
    let frame_counts = if let Some(facts) = payload.get(LTX_GUIDE_FRAME_COUNTS_KEY) {
        let facts = facts
            .as_array()
            .filter(|facts| facts.len() == count)
            .ok_or_else(|| {
                "LTX-2.3 guide metadata does not match the selected clips.".to_owned()
            })?;
        facts
            .iter()
            .map(|value| {
                if value.is_null() {
                    return Ok(None);
                }
                value
                    .as_u64()
                    .and_then(|frames| u32::try_from(frames).ok())
                    .map(Some)
                    .ok_or_else(|| "Invalid LTX-2.3 guide frame metadata.".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        // Older queued jobs and estimates without project metadata must bound every clip.
        vec![None; count]
    };
    ltx_guide_host_bytes(width, height, physical_frames, &frame_counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ltx_guide_admission_sums_every_guide_and_reserves_native_copies() {
        let width = 1280;
        let height = 704;
        let physical_frames = 1025;
        let required = ltx_guide_host_bytes(width, height, physical_frames, &[None; 8]).unwrap();
        assert_eq!(required, 44_378_357_760);
        assert_eq!(
            ltx_guide_host_bytes(width, height, physical_frames, &[Some(65), Some(57)]).unwrap(),
            u64::from(width * height) * 3 * 2 * (66 + 58)
        );
    }

    #[test]
    fn ltx_guide_admission_uses_ordered_project_facts_with_conservative_unknowns() {
        let mut payload = json!({"sourceClipAssetIds":["known", "unknown"]})
            .as_object()
            .unwrap()
            .clone();
        let price =
            |payload: &JsonObject| ltx_guide_host_bytes_from_payload(384, 256, 361, payload);
        assert_eq!(price(&payload).unwrap(), 384 * 256 * 6 * (362 + 362));
        payload.insert(LTX_GUIDE_FRAME_COUNTS_KEY.into(), json!([65, null]));
        assert_eq!(price(&payload).unwrap(), 384 * 256 * 6 * (66 + 362));
        payload.insert(LTX_GUIDE_FRAME_COUNTS_KEY.into(), json!([65]));
        assert!(price(&payload).is_err());
        payload.insert(LTX_GUIDE_FRAME_COUNTS_KEY.into(), json!([65, 362]));
        assert!(price(&payload).is_err());
    }

    #[test]
    fn ltx_guide_admission_refuses_overflow_and_empty_guide_metadata() {
        assert!(ltx_guide_host_bytes(u32::MAX, u32::MAX, 65, &[None]).is_err());
        assert!(ltx_guide_decode_limit(u32::MAX, None).is_err());
        assert!(ltx_guide_decode_limit(65, Some(0)).is_err());
        assert!(ltx_guide_decode_limit(65, Some(66)).is_err());
        assert_eq!(ltx_guide_decode_limit(65, None).unwrap(), 66);
    }
}
