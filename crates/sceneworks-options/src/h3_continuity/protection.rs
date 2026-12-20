use serde::{Deserialize, Deserializer, Serialize};

use super::validate_asset_id;

const H3_DIT_LAYERS: u32 = 50;
const LIGHTING_BLOCKS: [u32; 13] = [31, 32, 33, 36, 37, 38, 39, 40, 41, 42, 43, 44, 47];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum H3ProtectionPreset {
    #[default]
    Custom,
    Gentle,
    Strong,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum H3SceneSelection {
    #[default]
    Inherit,
    Replace,
    Reset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum H3SceneFrame {
    Origin,
    Tail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct H3SceneAnchorOptions {
    pub frame: H3SceneFrame,
    pub start_step: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct H3ProtectionAttentionOptions {
    pub balance: f32,
    #[serde(default = "lighting_blocks")]
    pub blocks: Vec<u32>,
}

fn lighting_blocks() -> Vec<u32> {
    LIGHTING_BLOCKS.to_vec()
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct H3ProtectionOptions {
    pub preset: H3ProtectionPreset,
    pub scene: H3SceneSelection,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scene_asset_id: Option<String>,
    pub front: Option<H3SceneAnchorOptions>,
    pub trailing: Option<H3SceneAnchorOptions>,
    pub context_noise: f32,
    pub attention: Option<H3ProtectionAttentionOptions>,
}

impl H3ProtectionOptions {
    pub fn needs_scene_tail(&self) -> bool {
        [self.front, self.trailing]
            .into_iter()
            .flatten()
            .any(|anchor| anchor.frame == H3SceneFrame::Tail)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct H3ProtectionWire {
    #[serde(default)]
    preset: H3ProtectionPreset,
    #[serde(default)]
    scene: H3SceneSelection,
    scene_asset_id: Option<String>,
    #[serde(default, deserialize_with = "authored_anchor")]
    front: Option<Option<H3SceneAnchorOptions>>,
    #[serde(default, deserialize_with = "authored_anchor")]
    trailing: Option<Option<H3SceneAnchorOptions>>,
    #[serde(default)]
    context_noise: f32,
    attention: Option<H3ProtectionAttentionOptions>,
}

// Explicit null turns off a preset anchor. Omission takes the preset's setting.
fn authored_anchor<'de, D>(
    deserializer: D,
) -> Result<Option<Option<H3SceneAnchorOptions>>, D::Error>
where
    D: Deserializer<'de>,
{
    Option::deserialize(deserializer).map(Some)
}

impl H3ProtectionWire {
    pub(super) fn resolve(
        self,
        steps: u32,
        veda: bool,
        held_planes: u32,
        new_planes: u32,
    ) -> Result<H3ProtectionOptions, String> {
        if self.scene == H3SceneSelection::Replace {
            validate_asset_id(
                "protection.sceneAssetId",
                self.scene_asset_id.as_deref().unwrap_or_default(),
            )?;
        } else if self.scene_asset_id.is_some() {
            return Err("A scene asset requires the replace scene setting.".to_owned());
        }
        let preset_front =
            (self.preset != H3ProtectionPreset::Custom).then_some(H3SceneAnchorOptions {
                frame: H3SceneFrame::Origin,
                start_step: steps / 2,
            });
        let preset_trailing =
            (self.preset == H3ProtectionPreset::Strong).then_some(H3SceneAnchorOptions {
                frame: H3SceneFrame::Tail,
                start_step: 0,
            });
        let front = self.front.unwrap_or(preset_front);
        let trailing = self.trailing.unwrap_or(preset_trailing);
        let has_anchor = front.is_some() || trailing.is_some();
        let has_scene = match self.scene {
            H3SceneSelection::Inherit => held_planes > 0,
            H3SceneSelection::Replace => true,
            H3SceneSelection::Reset => {
                if new_planes == 0 {
                    return Err(
                        "Starting a new H3 scene requires at least one generated plane.".to_owned(),
                    );
                }
                false
            }
        };
        if has_anchor && !has_scene {
            return Err("H3 anchors require an inherited or selected scene. Clear the anchors to start a fresh scene.".to_owned());
        }
        if [front, trailing]
            .into_iter()
            .flatten()
            .any(|anchor| anchor.start_step >= steps)
        {
            return Err(format!(
                "H3 anchor start steps must be below {steps}, the effective denoising step count."
            ));
        }
        if !self.context_noise.is_finite() || !(0.0..=1.0).contains(&self.context_noise) {
            return Err("H3 context noise must be between zero and one.".to_owned());
        }
        if self.context_noise > 0.0 && held_planes == 0 {
            return Err("H3 context noise requires linked motion.".to_owned());
        }
        if veda && trailing.is_some_and(|anchor| anchor.start_step != 0) {
            return Err("Delayed H3 trailing anchors require exact attention. Disable Veda or start the anchor at step zero.".to_owned());
        }
        if let Some(attention) = &self.attention {
            if !attention.balance.is_finite() || attention.balance < 0.0 {
                return Err("H3 attention balance must be finite and nonnegative.".to_owned());
            }
            let mut seen = [false; H3_DIT_LAYERS as usize];
            if attention.blocks.iter().any(|&block| {
                seen.get_mut(block as usize)
                    .is_none_or(|seen| std::mem::replace(seen, true))
            }) {
                return Err("Select distinct H3 attention block IDs from 0 through 49.".to_owned());
            }
            if attention.balance != 1.0 {
                if veda {
                    return Err(
                        "Selective H3 attention requires exact attention. Disable Veda.".to_owned(),
                    );
                }
                if attention.blocks.is_empty()
                    || !has_anchor
                    || new_planes == 0
                    || held_planes <= u32::from(front.is_some())
                {
                    return Err("Selective H3 attention needs selected blocks, a scene anchor, linked motion, and new video.".to_owned());
                }
            }
        }
        Ok(H3ProtectionOptions {
            preset: self.preset,
            scene: self.scene,
            scene_asset_id: self.scene_asset_id,
            front,
            trailing,
            context_noise: self.context_noise,
            attention: self.attention,
        })
    }
}
