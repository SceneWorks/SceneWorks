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
