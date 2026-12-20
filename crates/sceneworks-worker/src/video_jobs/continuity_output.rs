use sceneworks_core::attempt_staging::{StagedCompanionFile, STAGED_COMPANIONS_KEY};
use serde_json::Value;

use super::{h3_continuity::CapturedH3Take, ltx_continuity::CapturedLtxTake};
use crate::generation_lane::staging::SharedAttemptStager;
use crate::{WorkerError, WorkerResult};

pub(super) enum CapturedVideoTake {
    H3(Box<CapturedH3Take>),
    Ltx(Box<CapturedLtxTake>),
}

impl CapturedVideoTake {
    pub(super) async fn stage(
        self,
        stager: &SharedAttemptStager,
        asset_id: &str,
    ) -> WorkerResult<StagedVideoTake> {
        match self {
            Self::H3(capture) => capture.stage(stager, asset_id).await,
            Self::Ltx(capture) => capture.stage(stager, asset_id).await,
        }
    }
}

pub(super) struct StagedVideoTake {
    pub attachment_key: &'static str,
    pub attachment: Value,
    pub settings_key: &'static str,
    pub settings: Value,
    pub companion: StagedCompanionFile,
}

impl StagedVideoTake {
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
        object.insert(self.attachment_key.to_owned(), self.attachment);
        object.insert(self.settings_key.to_owned(), self.settings);
        Ok(())
    }
}
