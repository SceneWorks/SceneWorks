//! Server-authored inputs for native LTX-2.5 preparation of saved Catalog clips.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{TrainingDataset, TrainingModality, TrainingPlan};
use crate::contracts::JsonObject;

pub const PREPARATION_KEY: &str = "ltxClipPreparation";
pub const AUDIO_ENCODER_COMPONENT: &str = "ltx25_clip_audio_encoder";
pub const AUDIO_ENCODER_SHA256: &str =
    "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClipGeometry {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
}

impl ClipGeometry {
    pub fn validate(self) -> Result<(), String> {
        if !(1..=60).contains(&self.fps)
            || !(9..=1025).contains(&self.frames)
            || !(self.frames - 1).is_multiple_of(8)
            || ![self.width, self.height]
                .into_iter()
                .all(|axis| (512..=2048).contains(&axis) && axis.is_multiple_of(32))
        {
            return Err("The saved clip does not match the LTX-2.5 build geometry. Rebuild it for LTX-2.5 in Dataset Catalogs.".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ClipItem {
    pub item_index: usize,
    pub item_id: String,
    pub media_sha256: String,
    pub geometry: ClipGeometry,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClipPreparation {
    pub workflow: String,
    pub items: Vec<ClipItem>,
}

impl ClipPreparation {
    pub fn validate_for_plan(&self, plan: &TrainingPlan) -> Result<(), String> {
        if self.items.is_empty()
            || plan.target.base_model != "ltx_2_5"
            || !matches!(self.workflow.as_str(), "t2v_lora" | "i2v_lora")
            || plan.config.ltx_clip_options().workflow != Some(self.workflow.as_str())
        {
            return Err("Saved clip preparation does not match the frozen training plan.".into());
        }
        let mut previous = None;
        for clip in &self.items {
            clip.geometry.validate()?;
            if previous.is_some_and(|previous| previous >= clip.item_index)
                || crate::hashing::sha256_digest_from_hex(&clip.media_sha256).is_none()
                || plan.dataset.items.get(clip.item_index).is_none_or(|item| {
                    item.extra
                        .get("ltxPreparedBundlePath")
                        .and_then(Value::as_str)
                        .is_some_and(|path| !path.trim().is_empty())
                        || !std::path::Path::new(&item.image_path)
                            .extension()
                            .is_some_and(|extension| extension == "mp4")
                })
            {
                return Err(
                    "Saved clip preparation has an invalid item or replaces an attached bundle."
                        .into(),
                );
            }
            previous = Some(clip.item_index);
        }
        Ok(())
    }
}

/// The outer receipt is written by the Catalog's protected materializer. Video dataset updates
/// preserve the saved clip's media and provenance and accept only display-name and caption edits.
pub fn for_saved_dataset(
    dataset: &TrainingDataset,
    plan: &TrainingPlan,
) -> Result<Option<ClipPreparation>, String> {
    let Some(build) = dataset.extra.get("catalogMaterialization").filter(|build| {
        plan.target.base_model == "ltx_2_5"
            && dataset.modality == TrainingModality::Video
            && build["contractVersion"] == 1
            && build["mode"] == "kept-local-videos"
            && build
                .pointer("/videoProfile/target")
                .and_then(Value::as_str)
                == Some("ltx25")
    }) else {
        return Ok(None);
    };
    let missing = dataset
        .items
        .iter()
        .enumerate()
        .filter(|(_, item)| {
            item.extra
                .get("ltxPreparedBundlePath")
                .and_then(Value::as_str)
                .is_none_or(|path| path.trim().is_empty())
        })
        .collect::<Vec<_>>();
    if missing.is_empty() {
        return Ok(None);
    }
    let options = plan.config.ltx_clip_options();
    let workflow = options.workflow
        .filter(|workflow| matches!(*workflow, "t2v_lora" | "i2v_lora"))
        .ok_or("Automatic clip preparation supports text-to-video and image-to-video. Attach a prepared bundle to each clip for the selected workflow.")?;
    if options.has_custom_conditioning_tensor {
        return Err(
            "Attach prepared bundles for a workflow with a custom conditioning tensor.".into(),
        );
    }
    let profile = &build["videoProfile"];
    let geometry: ClipGeometry = serde_json::from_value(profile["geometry"].clone())
        .map_err(|_| "The saved LTX-2.5 build geometry is unavailable.")?;
    geometry.validate()?;
    let catalog_id = build["catalog"]["id"]
        .as_str()
        .filter(|id| !id.is_empty())
        .ok_or("The saved video dataset has no Catalog identity.")?;
    let selected_ids = build["selectedRecordIds"]
        .as_array()
        .ok_or("The saved video dataset has no verified clip selection.")?;
    let mut items = Vec::with_capacity(missing.len());
    for (item_index, item) in missing {
        let source = item
            .extra
            .get("videoSource")
            .ok_or("The saved clip has no verified Catalog source receipt.")?;
        if source["hasAudio"] != true {
            return Err(format!("Clip '{}' needs a saved audio track for native LTX-2.5 preparation. Rebuild it with audio or attach a prepared bundle.", item.display_name));
        }
        if source["profile"] != *profile
            || source["recordId"].as_str() != Some(&item.id)
            || source["catalogId"].as_str() != Some(catalog_id)
            || !selected_ids.iter().any(|id| id.as_str() == Some(&item.id))
            || item.width != Some(geometry.width)
            || item.height != Some(geometry.height)
        {
            return Err(format!("Clip '{}' does not match the verified LTX-2.5 build. Rebuild it in Dataset Catalogs.", item.display_name));
        }
        let media_sha256 = item
            .content_hash
            .clone()
            .filter(|hash| crate::hashing::sha256_digest_from_hex(hash).is_some())
            .ok_or_else(|| {
                format!(
                    "Clip '{}' has no verified media SHA-256.",
                    item.display_name
                )
            })?;
        items.push(ClipItem {
            item_index,
            item_id: item.id.clone(),
            media_sha256,
            geometry,
        });
    }
    let preparation = ClipPreparation {
        workflow: workflow.to_owned(),
        items,
    };
    preparation.validate_for_plan(plan)?;
    Ok(Some(preparation))
}

pub fn requests_audio_encoder(payload: &JsonObject) -> bool {
    payload.get("dryRun").and_then(Value::as_bool) == Some(false)
        && payload.get(PREPARATION_KEY).is_some_and(Value::is_object)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::{build_training_plan, builtin_training_targets, BuildTrainingPlan};
    use serde_json::json;

    #[test]
    fn ltx_clip_options_disable_whole_block_checkpointing_on_both_lanes() {
        for candle in [false, true] {
            let target = crate::training::effective_training_targets_for_candle(candle)
                .targets
                .into_iter()
                .find(|target| target.id == "ltx_2_5_video_lora")
                .unwrap();
            let mut config = target.defaults.clone();
            assert_eq!(target.limits["gradientCheckpointing"], false);
            assert_eq!(config.advanced["gradientCheckpointing"], false);
            crate::training::validate_training_config_for_target(&target, &config).unwrap();
            config
                .advanced
                .insert("gradientCheckpointing".to_owned(), json!(true));
            assert!(
                crate::training::validate_training_config_for_target(&target, &config)
                    .unwrap_err()
                    .to_string()
                    .contains("gradient checkpointing")
            );
        }
    }

    #[test]
    fn signed_catalog_profile_selects_saved_media_and_preserves_manual_bundles() {
        let profile =
            json!({"target":"ltx25", "geometry":{"width":512,"height":512,"frames":9,"fps":24}});
        let hash = "a".repeat(64);
        let mut dataset: TrainingDataset = serde_json::from_value(json!({
            "schemaVersion":1, "id":"ds_example", "version":1, "projectId":"project",
            "name":"Clips", "modality":"video", "status":"ready", "createdAt":"now", "updatedAt":"now",
            "catalogMaterialization":{"contractVersion":1, "mode":"kept-local-videos", "catalog":{"id":"catalog"},
                "videoProfile":profile, "selectedRecordIds":["first", "second"]},
            "items":[
                {"id":"first", "path":"videos/first.mp4", "caption":{"text":"a rotating box","source":"manual","triggerWords":["sks"]},
                 "displayName":"First", "width":512,"height":512,"addedAt":"now","contentHash":hash,
                 "videoSource":{"catalogId":"catalog","recordId":"first","hasAudio":true,"profile":profile,"selectedRange":{"frameCount":17}}},
                {"id":"second", "path":"videos/second.mp4", "caption":{"text":"manual bundle","source":"manual","triggerWords":[]},
                 "displayName":"Second", "addedAt":"now","ltxPreparedBundlePath":"prepared/second.safetensors"}
            ]
        })).unwrap();
        let target = builtin_training_targets()
            .targets
            .into_iter()
            .find(|target| target.id == "ltx_2_5_video_lora")
            .unwrap();
        let temp = tempfile::tempdir().unwrap();
        let mut plan = build_training_plan(BuildTrainingPlan {
            job_id: "job_test",
            target: &target,
            dataset: &dataset,
            config: target.defaults.clone(),
            preset: None,
            lora_id: "lora_test",
            base_model_path: "model".into(),
            dataset_root: temp.path(),
            output_dir: temp.path(),
            file_name: "test.safetensors".into(),
            created_at: "now".into(),
        })
        .unwrap();
        let result = for_saved_dataset(&dataset, &plan).unwrap().unwrap();
        let execution = crate::resolved_options::TrainingExecutionOptions::for_config(
            &plan.config,
            &plan.target.kernel,
            &plan.target.base_model,
        )
        .unwrap();
        assert_eq!(result.workflow, "t2v_lora");
        assert_eq!(execution.ltx_workflow.unwrap().value, result.workflow);
        assert!(
            !plan
                .config
                .ltx_clip_options()
                .has_custom_conditioning_tensor
        );
        for key in ["ltxVideo", "ltxAudio"] {
            assert_eq!(
                execution.model_options_wire.as_json_for_engine()[key]["conditions"],
                json!([])
            );
        }
        result.validate_for_plan(&plan).unwrap();
        assert_eq!(result.items.len(), 1);
        assert_eq!(result.items[0].media_sha256, hash);
        assert_eq!(result.items[0].geometry.frames, 9);
        assert!(plan.dataset.items[0].caption.contains("sks"));
        assert!(plan.dataset.items[0].caption.contains("a rotating box"));

        plan.config
            .advanced
            .insert("ltxWorkflow".into(), json!("i2v_lora"));
        assert_eq!(
            for_saved_dataset(&dataset, &plan)
                .unwrap()
                .unwrap()
                .workflow,
            "i2v_lora"
        );
        result.validate_for_plan(&plan).unwrap_err();
        for key in ["ltxVideo", "ltxAudio"] {
            let previous = plan.config.advanced[key].clone();
            plan.config.advanced.insert(
                key.to_owned(),
                json!({
                    "conditions": [{"type":"firstFrame"}, {"tensorKey":" \t"}]
                }),
            );
            assert!(for_saved_dataset(&dataset, &plan).unwrap().is_some());
            plan.config.advanced.insert(
                key.to_owned(),
                json!({
                    "conditions": [{"tensorKey":"custom_condition"}]
                }),
            );
            assert!(for_saved_dataset(&dataset, &plan)
                .unwrap_err()
                .contains("custom conditioning tensor"));
            plan.config.advanced.insert(key.to_owned(), previous);
        }
        dataset.items[0].extra.get_mut("videoSource").unwrap()["hasAudio"] = json!(false);
        assert!(for_saved_dataset(&dataset, &plan).is_err());
        dataset.items.remove(0);
        plan.config
            .advanced
            .insert("ltxWorkflow".into(), json!("a2a_ic_lora"));
        assert!(for_saved_dataset(&dataset, &plan).unwrap().is_none());
        dataset.extra.clear();
        assert!(for_saved_dataset(&dataset, &plan).unwrap().is_none());
    }
}
