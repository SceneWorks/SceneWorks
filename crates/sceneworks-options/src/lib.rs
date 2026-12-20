//! Portable declarations shared by the native application and browser. Loading the catalog
//! requires neither a database nor an installed model or inference runtime.
use serde::Serialize;
use serde_json::Value;

mod advanced;
pub mod asset_tags;
pub mod prompt_content;
mod requests;
mod requests_aux;
mod requests_yue2;
mod training;
pub mod upgrade;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Shape {
    Bool,
    Integer,
    Number,
    Text,
    Strings,
    Numbers,
    Object(&'static str),
    List(&'static str),
    OneOf(&'static str),
}

impl Shape {
    const fn renderer(self) -> &'static str {
        match self {
            Self::Bool => "checkbox",
            Self::Integer | Self::Number => "number",
            Self::Text => "text",
            Self::OneOf(_) => "select",
            Self::Strings | Self::Numbers => "list",
            Self::Object(schema) | Self::List(schema) => schema,
        }
    }
}

/// Literal uses the JSON spelling (including quotes on strings). Other variants identify
/// the authority that supplies an omitted value. Explicit submission remains distinguishable
/// from omission even when the payload and the resolved default compare equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum DefaultRule {
    Absent,
    Required,
    Literal(&'static str),
    Model(&'static str),
    Target(&'static str),
    Provider(&'static str),
    Inherit(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum IntentClass {
    WhatToMake,
    MachineBudget,
    Context,
}

/// Evaluated against the model and the selected backend/target's exported capabilities.
/// Positive facts require a declaration. ModelNotFalse preserves existing opt-out controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Predicate {
    Always,
    Operation(&'static str),
    Modality(&'static str),
    Family(&'static str),
    Capability(&'static str),
    Adapter(&'static str),
    Generator(&'static str),
    ModelId(&'static str),
    ModelField(&'static str),
    ModelNotFalse(&'static str),
    ModelContains(&'static str, &'static str),
    Not(&'static Predicate),
    Feature(&'static str),
    TrainingTarget(&'static str),
    TrainingKernel(&'static str),
    TrainingId(&'static str),
    Any(&'static [Predicate]),
    All(&'static [Predicate]),
}

pub struct OptionContext<'a> {
    /// Current request mode or job kind, supplied by the request owner.
    pub operation: &'a str,
    /// Product projection of ModelSpec. Includes authored limits and the selected defaults.
    pub model: &'a Value,
    /// Features of the selected native generator/provider, not the union of both backends.
    pub features: &'a Value,
    /// The effective training target, including per-platform defaults/limits.
    pub target: &'a Value,
}

fn field<'a>(root: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(root, |value, key| value.get(key))
}

/// Built-in rows and imported checkpoints spell some families differently (`moss_image` and
/// `moss-image`). The import spelling is what engine routing matches, so it stays stored as is.
pub(crate) fn same_family(left: &str, right: &str) -> bool {
    let spelled = |name: &str| name.replace('-', "_");
    left == right || spelled(left) == spelled(right)
}

fn enabled(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::Array(list) => !list.is_empty(),
        Value::Object(map) => !map.is_empty(),
        Value::String(text) => !text.is_empty(),
        _ => true,
    }
}

impl Predicate {
    pub fn matches(self, ctx: &OptionContext<'_>) -> bool {
        match self {
            Self::Always => true,
            Self::Operation(kind) => ctx.operation == kind,
            Self::Modality(kind) => ctx.model.get("type").and_then(Value::as_str) == Some(kind),
            Self::Family(family) => ctx
                .model
                .get("family")
                .and_then(Value::as_str)
                .is_some_and(|value| same_family(value, family)),
            Self::Capability(key) => ctx
                .model
                .get("capabilities")
                .and_then(Value::as_array)
                .is_some_and(|v| v.iter().any(|value| value.as_str() == Some(key))),
            Self::Adapter(key) => ctx.model.get("adapter").and_then(Value::as_str) == Some(key),
            Self::Generator(key) => field(ctx.features, "id").and_then(Value::as_str) == Some(key),
            Self::ModelId(key) => ctx.model.get("id").and_then(Value::as_str) == Some(key),
            Self::ModelField(key) => field(ctx.model, key).is_some_and(enabled),
            Self::ModelNotFalse(key) => field(ctx.model, key) != Some(&Value::Bool(false)),
            Self::ModelContains(path, expected) => field(ctx.model, path)
                .and_then(Value::as_array)
                .is_some_and(|values| values.iter().any(|value| value.as_str() == Some(expected))),
            Self::Not(predicate) => !predicate.matches(ctx),
            Self::Feature(key) => {
                field(ctx.features, key).is_some_and(enabled)
                    || ctx
                        .features
                        .as_array()
                        .is_some_and(|list| list.iter().any(|v| v.as_str() == Some(key)))
            }
            Self::TrainingTarget(key) => field(ctx.target, key).is_some_and(enabled),
            Self::TrainingKernel(key) => {
                ctx.target.get("kernel").and_then(Value::as_str) == Some(key)
            }
            Self::TrainingId(key) => ctx.target.get("id").and_then(Value::as_str) == Some(key),
            Self::Any(items) => items.iter().any(|it| it.matches(ctx)),
            Self::All(items) => items.iter().all(|it| it.matches(ctx)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Effect {
    pub when: &'static str,
    pub action: &'static str,
    pub target: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UiMeta {
    pub label: &'static str,
    pub renderer: &'static str,
    #[serde(skip_serializing_if = "str::is_empty")]
    pub group: &'static str,
    #[serde(skip_serializing_if = "str::is_empty")]
    pub tooltip: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<&'static str>,
    #[serde(skip_serializing_if = "str::is_empty")]
    pub placeholder: &'static str,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub emit_when_default: bool,
    /// Disclosures default collapsed (OPT-5).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub default_open: bool,
}

impl UiMeta {
    pub const fn new(label: &'static str, renderer: &'static str) -> Self {
        Self {
            label,
            renderer,
            group: "",
            tooltip: "",
            min: None,
            max: None,
            step: None,
            placeholder: "",
            emit_when_default: false,
            default_open: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OptionSpec {
    pub id: &'static str,
    /// Qualified parent of the wire field. Same-spelled fields on different request types
    /// may have different meanings (e.g. audio versus image guidance).
    pub location: &'static str,
    pub key: &'static str,
    pub aliases: &'static [&'static str],
    pub shape: Shape,
    pub default: DefaultRule,
    /// Product/target limit paths and the owning rule for structured and cross-field constraints.
    pub limits: &'static [&'static str],
    pub applies_when: Predicate,
    pub effects: &'static [Effect],
    pub intent: IntentClass,
    pub ui: UiMeta,
    /// Engine field, host operation or receipt which consumes the value.
    pub binding: &'static str,
    pub user_settable: bool,
    /// Authoring or request context no provider receives, copied as authored into a generated
    /// image's recorded settings ([`record_authored_context`]). Never set on an execution receipt.
    pub recorded: bool,
    /// Existing fallback/coercion behavior of this wire carrier.
    pub compatibility: &'static str,
}

impl OptionSpec {
    pub const fn new(
        id: &'static str,
        location: &'static str,
        key: &'static str,
        shape: Shape,
        default: DefaultRule,
        intent: IntentClass,
        binding: &'static str,
    ) -> Self {
        Self {
            id,
            location,
            key,
            aliases: &[],
            shape,
            default,
            limits: &[],
            applies_when: Predicate::Always,
            effects: &[],
            intent,
            ui: UiMeta::new(key, shape.renderer()),
            binding,
            user_settable: true,
            recorded: false,
            compatibility: "typed wire value",
        }
    }

    pub const fn aliases(mut self, aliases: &'static [&'static str]) -> Self {
        self.aliases = aliases;
        self
    }
    pub const fn limits(mut self, limits: &'static [&'static str]) -> Self {
        self.limits = limits;
        self
    }
    pub const fn applies(mut self, predicate: Predicate) -> Self {
        self.applies_when = predicate;
        self
    }
    pub const fn effects(mut self, effects: &'static [Effect]) -> Self {
        self.effects = effects;
        self
    }
    pub const fn ui(mut self, label: &'static str, renderer: &'static str) -> Self {
        self.ui.label = label;
        self.ui.renderer = renderer;
        self
    }
    pub const fn ui_group(mut self, group: &'static str) -> Self {
        self.ui.group = group;
        self
    }
    pub const fn ui_tooltip(mut self, tooltip: &'static str) -> Self {
        self.ui.tooltip = tooltip;
        self
    }
    pub const fn ui_bounds(
        mut self,
        min: Option<&'static str>,
        max: Option<&'static str>,
        step: Option<&'static str>,
    ) -> Self {
        self.ui.min = min;
        self.ui.max = max;
        self.ui.step = step;
        self
    }
    pub const fn ui_placeholder(mut self, placeholder: &'static str) -> Self {
        self.ui.placeholder = placeholder;
        self
    }
    pub const fn emit_when_default(mut self) -> Self {
        self.ui.emit_when_default = true;
        self
    }
    pub const fn internal(mut self) -> Self {
        self.user_settable = false;
        self.ui.renderer = "hidden";
        self
    }
    pub const fn recorded(mut self) -> Self {
        self.recorded = true;
        self
    }
    pub const fn compat(mut self, rule: &'static str) -> Self {
        self.compatibility = rule;
        self
    }

    pub fn read<'a>(&self, parent: &'a Value) -> Option<(&'static str, &'a Value)> {
        std::iter::once(self.key)
            .chain(self.aliases.iter().copied())
            .find_map(|name| parent.get(name).map(|value| (name, value)))
    }
}

pub fn registry() -> impl Iterator<Item = &'static OptionSpec> {
    advanced::SPECS
        .iter()
        .chain(requests::SPECS)
        .chain(requests_aux::SPECS)
        .chain(requests_yue2::SPECS)
        .chain(training::SPECS)
}

pub fn by_id(id: &str) -> Option<&'static OptionSpec> {
    registry().find(|option| option.id == id)
}

pub fn by_wire(location: &str, key: &str) -> Option<&'static OptionSpec> {
    let location = match location {
        "film.model.advanced" | "image.advanced" | "video.advanced" => "advanced",
        location if location.starts_with("advanced.mossImageAdvanced") => {
            return by_wire(&location.replacen("advanced.", "image.", 1), key)
        }
        location => location,
    };
    registry().find(|option| {
        option.location == location && (option.key == key || option.aliases.contains(&key))
    })
}

/// Copy the [`OptionSpec::recorded`] keys of an authored `advanced` object into an image's recorded
/// settings, so "Use this recipe" can restore the controls that shaped the request without reaching
/// a provider (the style picker, the pre-style prompt, the picked resolution).
///
/// Only registered keys are copied, and a value the worker already recorded wins, so an authored
/// payload can neither add an execution receipt nor replace one.
pub fn record_authored_context(
    authored: &serde_json::Map<String, Value>,
    recorded: &mut serde_json::Map<String, Value>,
) {
    for option in advanced::SPECS.iter().filter(|option| option.recorded) {
        if let Some(value) = authored.get(option.key) {
            recorded.entry(option.key).or_insert_with(|| value.clone());
        }
    }
}

pub mod validate;

pub mod contracts;
pub mod generation_contracts;
pub mod h3_composition;
pub mod h3_continuity;
pub mod h3_keyframes;
pub mod ids;
pub mod image_limits;
pub mod image_restoration;
pub mod image_sampling_controls;
pub mod kandinsky_imagesr;
pub mod limits;
pub mod ltx_continuity;
pub mod payload_util;
pub mod ref_mods;
pub mod request_validation;
pub mod sensenova_validation;
pub mod source_precision;
pub mod video_eligibility;
pub mod video_request;
pub mod video_windows;
pub mod yue2_validation;
pub const MAX_PROMPT_CHARS: usize = 4000;
/// Characters per token used to turn an image model's declared prompt window
/// (`image.maxPromptTokens`) into a character ceiling: English prose averages about four.
pub const PROMPT_CHARS_PER_TOKEN: usize = 4;
/// The widest image prompt any model may be sent: the largest declared window (MiniMax-H3-Image's
/// 4,096 tokens) at [`PROMPT_CHARS_PER_TOKEN`]. This is the pre-model shape bound; the model-aware
/// bound is [`image_prompt_char_limit`].
pub const MAX_IMAGE_PROMPT_CHARS: usize = 4096 * PROMPT_CHARS_PER_TOKEN;
/// The longest image `prompt` (and each of `prompts`) this model's request may carry.
///
/// A flat [`MAX_PROMPT_CHARS`] is far below what a long-window encoder reads: MiniMax-H3-Image
/// reads 4,096 tokens, about 16,000 characters, so a 4,000-character cap refused prompts the model
/// would have read in full. A model that declares `image.maxPromptTokens` gets that window in
/// characters, never below [`MAX_PROMPT_CHARS`] and never above [`MAX_IMAGE_PROMPT_CHARS`]; text the
/// encoder cannot read is still the engine's to truncate (and flag) or refuse.
pub fn image_prompt_char_limit(entry: &serde_json::Map<String, serde_json::Value>) -> usize {
    entry
        .get("image")
        .and_then(|image| image.get("maxPromptTokens"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|tokens| usize::try_from(tokens).ok())
        .map_or(MAX_PROMPT_CHARS, |tokens| {
            tokens
                .saturating_mul(PROMPT_CHARS_PER_TOKEN)
                .clamp(MAX_PROMPT_CHARS, MAX_IMAGE_PROMPT_CHARS)
        })
}
pub const MAX_JOB_POSES: usize = 64;
pub const MAX_JOB_LORAS: usize = 10;
pub fn is_moss_image(model: &str) -> bool {
    matches!(model, "moss_image_base" | "moss_image_sft")
}

pub mod admission_geometry;
pub mod image_request;

pub mod h3_veda;
pub mod jsonc;
pub mod minimax_h3_turbo;

pub mod prompt_enhancement;

pub mod h3_import_facts;

pub mod utility_validation;

pub mod training_validation;

mod effective_values;
/// Syntax-only compatibility for typed route probes; these helpers insert no defaults.
pub use effective_values::{legacy_image_flag, legacy_integer, legacy_number};

pub mod supra2;

pub mod chained_denoise_passes;
pub mod lossy_attention;
pub mod low_res_start;
pub mod moss_advanced;
pub mod moss_validation;
pub mod nag;
pub mod pag;
pub mod panel_schema;
pub mod step_cache;
