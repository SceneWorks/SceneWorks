//! The RefMod creation recipe as SceneWorks stores it (SW-6057).
//!
//! SceneWorks stores the inference [`RefModRecipe`] itself — every extraction control upstream
//! exposes, under the engine's stable camelCase field names — so a job payload, a creation preset,
//! a catalog entry and the artifact's provenance all carry one lossless shape. Two SceneWorks rules
//! sit on top of the engine type:
//!
//! * **Omitted fields take the identity preset** ([`recipe_from_value`]), not the engine's
//!   node-schema defaults: a request that names only `name` builds the community identity preset
//!   (encode, concept `identity`, short edge 1024, 8192 tokens). Every other field is read exactly
//!   as the engine reads it, and an unknown field is refused.
//! * **Catalog text bounds** ([`normalize_recipe`]): the name is sanitized as upstream does and is
//!   required, text is trimmed and bounded, tags are trimmed and de-duplicated in order; the engine
//!   [`RefModRecipe::validate`] then checks every numeric control.

use super::{
    sanitize_refmod_name, RefModError, REFMOD_MAX_DESCRIPTION_CHARS, REFMOD_MAX_NAME_CHARS,
};
use gen_core::refmod::RefModConcept;
pub use gen_core::refmod::RefModRecipe;
use serde::Serialize;
use serde_json::{Map, Value};

const RECIPE_FIELD: &str = "recipe";

/// Read an authored recipe. `None`/`null` is the identity preset with an empty name; an object
/// overlays the identity preset field by field (an empty `conceptType` reads as `generic`, as the
/// artifact metadata does). Unknown fields and wrong types are refused with the engine's message.
pub fn recipe_from_value(value: Option<&Value>) -> Result<RefModRecipe, RefModError> {
    let base = RefModRecipe::identity("");
    let authored = match value {
        None | Some(Value::Null) => return Ok(base),
        Some(Value::Object(object)) => object,
        Some(_) => {
            return Err(RefModError::new(
                RECIPE_FIELD,
                "recipe must be an object of RefMod extraction settings",
            ))
        }
    };
    let Value::Object(mut merged) = serde_json::to_value(&base).map_err(|error| {
        RefModError::new(
            RECIPE_FIELD,
            format!("recipe could not be encoded: {error}"),
        )
    })?
    else {
        unreachable!("a recipe serializes as an object");
    };
    for (key, field) in authored {
        let field = match (key.as_str(), field) {
            ("conceptType", Value::String(concept)) if concept.trim().is_empty() => {
                Value::String(RefModConcept::Generic.as_str().to_owned())
            }
            _ => field.clone(),
        };
        merged.insert(key.clone(), field);
    }
    serde_json::from_value(Value::Object(merged))
        .map_err(|error| RefModError::new(RECIPE_FIELD, format!("recipe: {error}")))
}

/// The validated, canonical recipe a job runs: name sanitized (upstream `_sanitize_name`) and
/// required, description trimmed, tags trimmed and de-duplicated in order, the catalog text bounds,
/// then every engine bound ([`RefModRecipe::validate`]).
pub fn normalize_recipe(recipe: &RefModRecipe) -> Result<RefModRecipe, RefModError> {
    let name = sanitize_refmod_name(&recipe.name);
    if name.is_empty() {
        return Err(RefModError::new(
            "recipe.name",
            "recipe.name is required: give the RefMod a name",
        ));
    }
    if name.chars().count() > REFMOD_MAX_NAME_CHARS {
        return Err(RefModError::new(
            "recipe.name",
            format!("recipe.name must be at most {REFMOD_MAX_NAME_CHARS} characters"),
        ));
    }
    let description = recipe.description.trim().to_owned();
    if description.chars().count() > REFMOD_MAX_DESCRIPTION_CHARS {
        return Err(RefModError::new(
            "recipe.description",
            format!("recipe.description must be at most {REFMOD_MAX_DESCRIPTION_CHARS} characters"),
        ));
    }
    let mut tags: Vec<String> = Vec::new();
    for tag in recipe.user_tags() {
        if !tags.contains(&tag) {
            tags.push(tag);
        }
    }
    let normalized = RefModRecipe {
        name,
        description,
        tags,
        ..recipe.clone()
    };
    normalized
        .validate()
        .map_err(|error| RefModError::new(RECIPE_FIELD, format!("recipe: {error}")))?;
    Ok(normalized)
}

/// [`normalize_recipe`] for a preview or a saved preset: both are meaningful before the RefMod has
/// a name, so an empty name is checked as a placeholder and returned empty.
pub fn preview_recipe(recipe: &RefModRecipe) -> Result<RefModRecipe, RefModError> {
    if !sanitize_refmod_name(&recipe.name).is_empty() {
        return normalize_recipe(recipe);
    }
    let named = RefModRecipe {
        name: "preview".to_owned(),
        ..recipe.clone()
    };
    Ok(RefModRecipe {
        name: String::new(),
        ..normalize_recipe(&named)?
    })
}

/// A read-only creation preset SceneWorks ships: upstream's three extraction methods.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModBuiltinPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub recipe: RefModRecipe,
}

/// The built-in creation presets, identity first (the default): the community identity preset, and
/// upstream `training` mode without ("pooled") and with ("refined") refinement.
pub fn builtin_refmod_presets() -> Vec<RefModBuiltinPreset> {
    vec![
        RefModBuiltinPreset {
            id: "builtin_identity",
            name: "Identity (encode)",
            description: "Encode mode, concept identity, short edge 1024, 8192 tokens — the \
                          community identity preset; keeps each source's full-resolution encode.",
            recipe: RefModRecipe::identity(""),
        },
        RefModBuiltinPreset {
            id: "builtin_pooled",
            name: "Pooled (training, no refinement)",
            description: "Training mode with 0 refinement steps: each source is average-pooled to \
                          the pool grid.",
            recipe: RefModRecipe::pooled(""),
        },
        RefModBuiltinPreset {
            id: "builtin_refined",
            name: "Refined (training, 500 steps)",
            description: "Training mode with upstream's 500 refinement steps against the full \
                          encode.",
            recipe: RefModRecipe::refined(""),
        },
    ]
}

/// Upstream's concept categories, in order, with their verbatim descriptions — the list every
/// layer (UI, API, MCP) shows, read from the engine.
pub fn refmod_concepts() -> Vec<Value> {
    RefModConcept::ALL
        .into_iter()
        .map(|concept| {
            let mut entry = Map::new();
            entry.insert("id".to_owned(), Value::String(concept.as_str().to_owned()));
            entry.insert(
                "description".to_owned(),
                Value::String(concept.upstream_description().to_owned()),
            );
            Value::Object(entry)
        })
        .collect()
}
