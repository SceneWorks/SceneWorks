//! Typed panel schema export for the generated studio UI (OPT-5 / APP-3).
//! Derived directly from `OptionSpec` declarations so browser panels never duplicate
//! option ids, defaults, predicates, or declared side effects.
//!
//! Options are partitioned into top-level domain buckets (`shared`, `image`, `video`,
//! `audio`, `training`, `character`, `other`) so lazy-loaded studio chunks only bundle
//! the options they render via Vite named JSON tree-shaking, while one generated file
//! remains the single source of truth for every user-settable `OptionSpec`.

use crate::{registry, DefaultRule, Effect, IntentClass, OptionSpec, Predicate, Shape, UiMeta};
use serde::Serialize;

pub const PANEL_SCHEMA_VERSION: u32 = 1;

/// Enumerated custom renderers for structured shapes (IMPLEMENTATION_PLAN §4.2 / REQUIREMENTS OPT-5).
/// The 12 core structured renderer families plus explicit composite studio controls.
pub const CUSTOM_RENDERERS: &[&str] = &[
    // 12 structured shapes from IMPLEMENTATION_PLAN §4.2 / REQUIREMENTS OPT-5:
    "phaseEditor",
    "poseEditor",
    "layoutEditor",
    "structuredPrompt",
    "h3Veda",
    "mossImage",
    "mossImageEdit",
    "mossImageAdvanced",
    "mossOrdinary",
    "mossTensor",
    "promptBatch",
    "sampleIndex",
    "numberPair",
    "yue2Lab",
    "ideogramCaption",
    "characterBuilder",
    // Explicit composite option renderers backed by OptionSpec entries:
    "appearanceMenu",
    "aspectResolution",
    "chainedDenoisePasses",
    "h3ImageSampler",
    "irisRestore",
    "lossyAttention",
    "lowResStart",
    "nag",
    "pag",
    "stepCache",
];

fn is_always(predicate: &Predicate) -> bool {
    *predicate == Predicate::Always
}

fn is_absent(rule: &DefaultRule) -> bool {
    *rule == DefaultRule::Absent
}

fn slice_is_empty<T>(slice: &&[T]) -> bool {
    slice.is_empty()
}

fn is_what_to_make(intent: &IntentClass) -> bool {
    *intent == IntentClass::WhatToMake
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PanelOptionSpec {
    pub id: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key: Option<&'static str>,
    pub shape: Shape,
    #[serde(skip_serializing_if = "is_absent")]
    pub default: DefaultRule,
    #[serde(skip_serializing_if = "is_always")]
    pub applies_when: Predicate,
    #[serde(skip_serializing_if = "slice_is_empty")]
    pub effects: &'static [Effect],
    #[serde(skip_serializing_if = "is_what_to_make")]
    pub intent: IntentClass,
    pub ui: UiMeta,
}

impl From<&'static OptionSpec> for PanelOptionSpec {
    fn from(spec: &'static OptionSpec) -> Self {
        let derivable = spec
            .id
            .rsplit_once('.')
            .is_some_and(|(loc, key)| loc == spec.location && key == spec.key);
        Self {
            id: spec.id,
            location: (!derivable).then_some(spec.location),
            key: (!derivable).then_some(spec.key),
            shape: spec.shape,
            default: spec.default,
            applies_when: spec.applies_when,
            effects: spec.effects,
            intent: spec.intent,
            ui: spec.ui,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImagePanelSchema {
    pub schema_version: u32,
    pub custom_renderers: &'static [&'static str],
    pub shared: Vec<PanelOptionSpec>,
    pub image: Vec<PanelOptionSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VideoPanelSchema {
    pub schema_version: u32,
    pub custom_renderers: &'static [&'static str],
    pub shared: Vec<PanelOptionSpec>,
    pub video: Vec<PanelOptionSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioPanelSchema {
    pub schema_version: u32,
    pub custom_renderers: &'static [&'static str],
    pub audio: Vec<PanelOptionSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingPanelSchema {
    pub schema_version: u32,
    pub custom_renderers: &'static [&'static str],
    pub training: Vec<PanelOptionSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DocumentPanelSchema {
    pub schema_version: u32,
    pub custom_renderers: &'static [&'static str],
    pub shared: Vec<PanelOptionSpec>,
    pub document: Vec<PanelOptionSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CharacterPanelSchema {
    pub schema_version: u32,
    pub custom_renderers: &'static [&'static str],
    pub character: Vec<PanelOptionSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PanelSchema {
    pub schema_version: u32,
    pub custom_renderers: &'static [&'static str],
    pub shared: Vec<PanelOptionSpec>,
    pub image: Vec<PanelOptionSpec>,
    pub video: Vec<PanelOptionSpec>,
    pub audio: Vec<PanelOptionSpec>,
    pub training: Vec<PanelOptionSpec>,
    pub character: Vec<PanelOptionSpec>,
    pub other: Vec<PanelOptionSpec>,
}

impl PanelSchema {
    pub fn total_options(&self) -> usize {
        self.shared.len()
            + self.image.len()
            + self.video.len()
            + self.audio.len()
            + self.training.len()
            + self.character.len()
            + self.other.len()
    }

    pub fn all_options(&self) -> impl Iterator<Item = &PanelOptionSpec> {
        self.shared
            .iter()
            .chain(&self.image)
            .chain(&self.video)
            .chain(&self.audio)
            .chain(&self.training)
            .chain(&self.character)
            .chain(&self.other)
    }
}

fn predicate_mentions_video_only(predicate: Predicate) -> bool {
    match predicate {
        Predicate::Modality("video")
        | Predicate::Family("ltx-video")
        | Predicate::Family("minimax-h3")
        | Predicate::Family("svd")
        | Predicate::Generator("ltx_2_5")
        | Predicate::Generator("ltx_2_5_distilled")
        | Predicate::Capability("extend_clip")
        | Predicate::Capability("video_bridge")
        | Predicate::Capability("video_to_video")
        | Predicate::Capability("replace_person")
        | Predicate::Operation("personTrack")
        | Predicate::Operation("personDetect")
        | Predicate::ModelField("video.supportsLightning")
        | Predicate::ModelField("resources.distilledCheckpoint") => true,
        Predicate::All(items) | Predicate::Any(items) => {
            !items.is_empty()
                && items
                    .iter()
                    .all(|item| predicate_mentions_video_only(*item))
        }
        _ => false,
    }
}

fn predicate_mentions_image_only(predicate: Predicate) -> bool {
    match predicate {
        Predicate::Modality("image")
        | Predicate::Family("moss_image")
        | Predicate::Family("ideogram-4-6-dev")
        | Predicate::Family("ideogram")
        | Predicate::Family("flux3")
        | Predicate::Family("sdxl")
        | Predicate::Adapter("pulid_flux")
        | Predicate::Capability("image_detail")
        | Predicate::Feature("low_res_start")
        | Predicate::Feature("decoders")
        | Predicate::Feature("supports_alpha_output")
        | Predicate::ModelField("supportsAlphaOutput")
        | Predicate::ModelField("pag")
        | Predicate::ModelField("ui.pid")
        | Predicate::ModelField("ui.poseLibrary")
        | Predicate::ModelField("ui.controlModes")
        | Predicate::ModelField("ui.identityStructure")
        | Predicate::ModelField("ui.variationStrength")
        | Predicate::ModelField("ui.img2img")
        | Predicate::ModelField("ui.textStyleGain")
        | Predicate::ModelField("ui.viewAngles")
        | Predicate::ModelField("image.supportsCfgInterval")
        | Predicate::ModelField("image.captionOverflowPolicies")
        | Predicate::ModelField("image.supportsH3ImageSampler")
        | Predicate::ModelContains("loraCompatibility.types", "acceleration") => true,
        Predicate::All(items) | Predicate::Any(items) => {
            !items.is_empty()
                && items
                    .iter()
                    .all(|item| predicate_mentions_image_only(*item))
        }
        _ => false,
    }
}

fn domain_of(spec: &OptionSpec) -> &'static str {
    let root = spec.location.split('.').next().unwrap_or("");
    match root {
        "image" => "image",
        "video" | "videoUpscale" => "video",
        "audio" | "yue2" | "yue2Version" => "audio",
        "training" => "training",
        "characterTest" => "character",
        "advanced" => {
            if spec.location.starts_with("advanced.timelineContext")
                || spec.location.starts_with("advanced.veda")
                || predicate_mentions_video_only(spec.applies_when)
            {
                "video"
            } else if spec.location.starts_with("advanced.mossImage")
                || spec.location.starts_with("advanced.structuredPrompt")
                || spec.location.starts_with("advanced.flux3_layout")
                || spec.location.starts_with("advanced.lowResStart")
                || spec.location.starts_with("advanced.pag")
                || spec.location.starts_with("advanced.phases")
                || spec.location.starts_with("advanced.poses")
                || spec.location.starts_with("advanced.pidCheckpoint")
                || spec.location.starts_with("advanced.controlWeights")
                || predicate_mentions_image_only(spec.applies_when)
            {
                "image"
            } else if matches!(spec.applies_when, Predicate::Capability("interleave")) {
                "other"
            } else {
                "shared"
            }
        }
        _ => "other",
    }
}

pub fn schema() -> PanelSchema {
    let mut shared = Vec::new();
    let mut image = Vec::new();
    let mut video = Vec::new();
    let mut audio = Vec::new();
    let mut training = Vec::new();
    let mut character = Vec::new();
    let mut other = Vec::new();

    for spec in registry().filter(|spec| spec.user_settable && spec.ui.renderer != "hidden") {
        let entry = PanelOptionSpec::from(spec);
        match domain_of(spec) {
            "shared" => shared.push(entry),
            "image" => image.push(entry),
            "video" => video.push(entry),
            "audio" => audio.push(entry),
            "training" => training.push(entry),
            "character" => character.push(entry),
            _ => other.push(entry),
        }
    }

    PanelSchema {
        schema_version: PANEL_SCHEMA_VERSION,
        custom_renderers: CUSTOM_RENDERERS,
        shared,
        image,
        video,
        audio,
        training,
        character,
        other,
    }
}

pub fn image_schema() -> ImagePanelSchema {
    let full = schema();
    ImagePanelSchema {
        schema_version: full.schema_version,
        custom_renderers: full.custom_renderers,
        shared: full.shared,
        image: full.image,
    }
}

pub fn video_schema() -> VideoPanelSchema {
    let full = schema();
    VideoPanelSchema {
        schema_version: full.schema_version,
        custom_renderers: full.custom_renderers,
        shared: full.shared,
        video: full.video,
    }
}

pub fn audio_schema() -> AudioPanelSchema {
    let full = schema();
    AudioPanelSchema {
        schema_version: full.schema_version,
        custom_renderers: full.custom_renderers,
        audio: full.audio,
    }
}

pub fn training_schema() -> TrainingPanelSchema {
    let full = schema();
    TrainingPanelSchema {
        schema_version: full.schema_version,
        custom_renderers: full.custom_renderers,
        training: full.training,
    }
}

pub fn document_schema() -> DocumentPanelSchema {
    let full = schema();
    let document = full
        .other
        .into_iter()
        .filter(|spec| spec.id.starts_with("interleave.") || spec.id.starts_with("advanced."))
        .collect();
    DocumentPanelSchema {
        schema_version: full.schema_version,
        custom_renderers: full.custom_renderers,
        // NAG is shared by image and video generation only: document (interleave) requests
        // refuse it (`nag::requested_nag_for_kind`), so the document panel never offers it.
        shared: full
            .shared
            .into_iter()
            .filter(|spec| !spec.id.starts_with("advanced.nag"))
            .collect(),
        document,
    }
}

pub fn character_schema() -> CharacterPanelSchema {
    let full = schema();
    CharacterPanelSchema {
        schema_version: full.schema_version,
        custom_renderers: full.custom_renderers,
        character: full.character,
    }
}
