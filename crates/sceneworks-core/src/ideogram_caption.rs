//! Canonical Ideogram 4 JSON-caption serialization — the Rust twin of the web's
//! `apps/web/src/ideogramCaption.js` `orderCaption` + `serializeCaption` + `parseMagicPromptCaption`
//! (epic 4725). Ideogram 4 is trained EXCLUSIVELY on structured JSON captions whose key order is
//! quality-relevant (its `CaptionVerifier`), so a caption handed to the engine must be re-emitted in
//! the canonical key order, with non-schema keys dropped, in Python `json.dumps(ensure_ascii=False)`
//! spacing (`", "` / `": "`) — the exact byte format the model saw in training.
//!
//! The API's headless auto-caption (sc-6519) cleans the magic-prompt utility model's reply through
//! [`serialize_magic_prompt_caption`] so the headless engine payload is byte-for-byte the one the web
//! produces: the stray top-level `aspect_ratio` the prompt emits is dropped, the model's unreliable
//! full-image element bboxes are stripped, and canonical order is imposed.

use serde_json::{json, Value};

/// Canonical top-level caption key order. `compositional_deconstruction` is the only required section;
/// `high_level_description` / `style_description` are optional.
const TOP_LEVEL_KEYS: &[&str] = &[
    "high_level_description",
    "style_description",
    "compositional_deconstruction",
];
/// Style-block key order when the `photo` discriminator is present.
const STYLE_KEY_ORDER_PHOTO: &[&str] =
    &["aesthetics", "lighting", "photo", "medium", "color_palette"];
/// Style-block key order for an `art_style` block — note `art_style` sits AFTER `medium`, not in
/// photo's discriminator slot (the verifier's actual rule).
const STYLE_KEY_ORDER_NON_PHOTO: &[&str] = &[
    "aesthetics",
    "lighting",
    "medium",
    "art_style",
    "color_palette",
];
const ELEMENT_KEY_ORDER_OBJ: &[&str] = &["type", "bbox", "desc", "color_palette"];
const ELEMENT_KEY_ORDER_TEXT: &[&str] = &["type", "bbox", "text", "desc", "color_palette"];

/// True when `value` is a structured caption — a JSON object carrying the `compositional_deconstruction`
/// object the model's `CaptionVerifier` requires. Mirrors the web validator's required-section rule.
pub fn is_caption(value: &Value) -> bool {
    value.as_object().is_some_and(|map| {
        map.get("compositional_deconstruction")
            .is_some_and(Value::is_object)
    })
}

/// The whole-image `style_description.color_palette` limit (the web verifier's `STYLE_PALETTE_MAX`).
const STYLE_PALETTE_MAX: usize = 16;
/// The per-element `color_palette` limit (the web verifier's `ELEMENT_PALETTE_MAX`).
const ELEMENT_PALETTE_MAX: usize = 5;
/// A palette color (the web verifier's `HEX_COLOR_RE`).
const HEX_COLOR_PATTERN: &str = "^#[0-9A-F]{6}$";
/// The top-level key the magic-prompt contract asks for first; both parsers drop it.
pub const MAGIC_PROMPT_ASPECT_RATIO_KEY: &str = "aspect_ratio";

/// The decode schema of an image-grounded caption reply (`ideogram_image_caption_v1.txt` and its
/// mood-board twin, SW-7403), built from the verifier's key lists above. A property is optional
/// exactly where the verifier treats it as optional (only `compositional_deconstruction`, with its
/// `background` and `elements`, must exist). `style_description` carries exactly one of `photo` and
/// `art_style`, placed right after `medium` as the prompt asks; an element is an `obj` or a `text`
/// element. Every object is closed, because the verifier refuses unknown keys.
pub fn caption_reply_schema() -> Value {
    caption_schema(TOP_LEVEL_KEYS, true)
}

/// The decode schema of a magic-prompt reply (`ideogram_magic_prompt_v1.txt`, SW-7403): the
/// contract's leading `aspect_ratio` (optional, because both parsers drop it), then the caption's
/// `high_level_description` and `compositional_deconstruction`. The magic-prompt contract writes no
/// `style_description` and no element palettes.
pub fn magic_prompt_reply_schema() -> Value {
    let mut schema = caption_schema(
        &["high_level_description", "compositional_deconstruction"],
        false,
    );
    let mut properties = serde_json::Map::new();
    properties.insert(
        MAGIC_PROMPT_ASPECT_RATIO_KEY.to_owned(),
        json!({"type": "string", "pattern": "^[1-9][0-9]*:[1-9][0-9]*$"}),
    );
    if let Some(Value::Object(caption)) = schema.get_mut("properties").map(Value::take) {
        properties.extend(caption);
    }
    schema["properties"] = Value::Object(properties);
    schema
}

fn caption_schema(top_level: &[&str], palettes: bool) -> Value {
    let string = || json!({"type": "string"});
    let palette = |max: usize| {
        json!({
            "type": "array",
            "items": {"type": "string", "pattern": HEX_COLOR_PATTERN},
            "maxItems": max,
        })
    };
    let style = |discriminator: &str| {
        // The prompt places the discriminator right after `medium`: the non-photo order with
        // `art_style` replaced. The serializer re-emits a photo block in its canonical order.
        let properties = STYLE_KEY_ORDER_NON_PHOTO
            .iter()
            .map(|&key| match key {
                "art_style" => (discriminator.to_owned(), string()),
                "color_palette" => (key.to_owned(), palette(STYLE_PALETTE_MAX)),
                _ => (key.to_owned(), string()),
            })
            .collect();
        closed_object(properties, &[discriminator])
    };
    let element = |kind: &str, order: &[&str]| {
        let properties = order
            .iter()
            .filter(|&&key| palettes || key != "color_palette")
            .map(|&key| {
                let schema = match key {
                    "type" => json!({"type": "string", "const": kind}),
                    "bbox" => json!({
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    }),
                    "color_palette" => palette(ELEMENT_PALETTE_MAX),
                    _ => string(),
                };
                (key.to_owned(), schema)
            })
            .collect();
        closed_object(properties, &["type"])
    };
    let composition = closed_object(
        [
            ("background".to_owned(), string()),
            (
                "elements".to_owned(),
                json!({"type": "array", "items": {"anyOf": [
                    element("obj", ELEMENT_KEY_ORDER_OBJ),
                    element("text", ELEMENT_KEY_ORDER_TEXT),
                ]}}),
            ),
        ]
        .into_iter()
        .collect(),
        &["background", "elements"],
    );
    let properties = top_level
        .iter()
        .map(|&key| {
            let schema = match key {
                "style_description" => json!({"anyOf": [style("photo"), style("art_style")]}),
                "compositional_deconstruction" => composition.clone(),
                _ => string(),
            };
            (key.to_owned(), schema)
        })
        .collect();
    closed_object(properties, &["compositional_deconstruction"])
}

fn closed_object(properties: serde_json::Map<String, Value>, required: &[&str]) -> Value {
    json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    })
}

/// Merge a catalog style into an existing `aesthetics` value (sc-13224): the user's words come
/// FIRST, then the catalog style, joined so the result reads as prose. Empty/absent `existing`
/// yields just the style. Byte-identical to the web twin `mergeAestheticsText` in
/// `apps/web/src/ideogramCaption.js`, pinned by the shared `documents/ideogram-style-injection.fixtures.json`.
pub fn merge_aesthetics_text(existing: &str, style_text: &str) -> String {
    let style = style_text.trim();
    let base = existing.trim_end();
    if style.is_empty() {
        return base.to_owned();
    }
    if base.is_empty() {
        return style.to_owned();
    }
    let ends_sentence = matches!(base.chars().last(), Some('.' | '!' | '?'));
    format!("{base}{}{style}", if ends_sentence { " " } else { ". " })
}

/// Return a NEW caption value with the catalog `style_text` merged into `style_description.aesthetics`
/// (sc-13224) — the Style-axis parity for structured JSON-caption models. `aesthetics` exists in both
/// the photo and non-photo style variants, so injecting it never touches an existing `photo`/`art_style`
/// discriminator and (being the first key in both canonical orders) never drifts key order. A no-op
/// clone when `style_text` is empty/whitespace or `value` is not a JSON object. When `style_description`
/// is absent it is created, and when an existing style block carries NEITHER `photo` nor `art_style` we
/// seed a default `photo: ""` discriminator (matching the builder's own `setStyleEnabled` default) so
/// the result is a VALID photo-caption style block rather than an `aesthetics`-only block that the
/// verifier rejects (it requires exactly one discriminator). We never infer photo-vs-art from the
/// text — `photo` is simply the safe default when there is no discriminator to preserve. A style block
/// that already has a discriminator is left untouched. The twin of the web's `injectStyleIntoCaption`.
pub fn merge_style_into_caption(value: &Value, style_text: &str) -> Value {
    let style = style_text.trim();
    let Some(obj) = value.as_object() else {
        return value.clone();
    };
    if style.is_empty() {
        return value.clone();
    }
    let mut out = obj.clone();
    let existing_style = out
        .get("style_description")
        .and_then(Value::as_object)
        .cloned();
    let existing_aesthetics = existing_style
        .as_ref()
        .and_then(|style_obj| style_obj.get("aesthetics"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let merged = merge_aesthetics_text(existing_aesthetics, style);
    let mut style_obj = existing_style.unwrap_or_default();
    let has_discriminator = style_obj.contains_key("photo") || style_obj.contains_key("art_style");
    style_obj.insert("aesthetics".to_owned(), Value::String(merged));
    if !has_discriminator {
        style_obj.insert("photo".to_owned(), Value::String(String::new()));
    }
    out.insert("style_description".to_owned(), Value::Object(style_obj));
    Value::Object(out)
}

/// Clean + canonicalize a magic-prompt reply for the engine (the web's `parseMagicPromptCaption` +
/// `serializeCaption`): `None` unless `value` is a structured caption; otherwise the canonical-order
/// string with non-schema keys dropped (the stray top-level `aspect_ratio`) and element bboxes
/// stripped (the model's full-image box guesses are unreliable — the reference strips them by
/// default). Byte-for-byte the string the web hands the engine.
pub fn serialize_magic_prompt_caption(value: &Value) -> Option<String> {
    is_caption(value).then(|| serialize_caption(value, true))
}

/// Re-emit a caption in canonical key order with `json.dumps(ensure_ascii=False)` spacing.
/// `strip_bboxes` drops element bboxes (the magic-prompt path); pass `false` to preserve a
/// user-authored caption's boxes verbatim.
pub fn serialize_caption(value: &Value, strip_bboxes: bool) -> String {
    let Some(obj) = value.as_object() else {
        return emit_value(value);
    };
    let mut parts: Vec<String> = Vec::new();
    for &key in TOP_LEVEL_KEYS {
        let Some(field) = obj.get(key) else { continue };
        let emitted = match key {
            "style_description" => emit_ordered(field, style_order(field), &[]),
            "compositional_deconstruction" => emit_composition(field, strip_bboxes),
            _ => emit_value(field),
        };
        parts.push(format!("{}: {emitted}", emit_key(key)));
    }
    format!("{{{}}}", parts.join(", "))
}

/// Emit the `compositional_deconstruction` section: `background` then `elements`, each element keyed
/// in its obj/text canonical order (and bboxes stripped when `strip_bboxes`).
fn emit_composition(cd: &Value, strip_bboxes: bool) -> String {
    let Some(obj) = cd.as_object() else {
        return emit_value(cd);
    };
    let mut parts: Vec<String> = Vec::new();
    if let Some(background) = obj.get("background") {
        parts.push(format!(
            "{}: {}",
            emit_key("background"),
            emit_value(background)
        ));
    }
    if let Some(elements) = obj.get("elements") {
        let emitted = match elements.as_array() {
            Some(items) => {
                let els: Vec<String> = items
                    .iter()
                    .map(|el| emit_element(el, strip_bboxes))
                    .collect();
                format!("[{}]", els.join(", "))
            }
            None => emit_value(elements),
        };
        parts.push(format!("{}: {emitted}", emit_key("elements")));
    }
    format!("{{{}}}", parts.join(", "))
}

fn emit_element(el: &Value, strip_bboxes: bool) -> String {
    let order = if el.get("type").and_then(Value::as_str) == Some("text") {
        ELEMENT_KEY_ORDER_TEXT
    } else {
        ELEMENT_KEY_ORDER_OBJ
    };
    let skip: &[&str] = if strip_bboxes { &["bbox"] } else { &[] };
    emit_ordered(el, order, skip)
}

/// Emit an object's keys in `order`, skipping `skip` and any key not present.
fn emit_ordered(value: &Value, order: &[&str], skip: &[&str]) -> String {
    let Some(obj) = value.as_object() else {
        return emit_value(value);
    };
    let parts: Vec<String> = order
        .iter()
        .filter(|key| !skip.contains(*key))
        .filter_map(|&key| {
            obj.get(key)
                .map(|field| format!("{}: {}", emit_key(key), emit_value(field)))
        })
        .collect();
    format!("{{{}}}", parts.join(", "))
}

/// Photo discriminator wins (both present, or photo-only); an `art_style`-only block uses the
/// non-photo order — mirrors the web's `styleOrderFor`.
fn style_order(style: &Value) -> &'static [&'static str] {
    if style.get("photo").is_some() {
        STYLE_KEY_ORDER_PHOTO
    } else {
        STYLE_KEY_ORDER_NON_PHOTO
    }
}

/// Emit an arbitrary JSON value with `json.dumps(ensure_ascii=False)` default spacing (`", "` / `": "`),
/// preserving array order and (for an opaque nested object) serde's key order. `serde_json::to_string`
/// already escapes strings the ensure_ascii=False way (literal UTF-8, escaped control / `"` / `\`); we
/// only add the separator spaces.
fn emit_value(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(emit_value).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, field)| format!("{}: {}", emit_key(key), emit_value(field)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        other => serde_json::to_string(other).unwrap_or_else(|_| "null".to_owned()),
    }
}

fn emit_key(key: &str) -> String {
    serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn is_caption_requires_the_composition_section() {
        assert!(is_caption(
            &json!({"compositional_deconstruction": {"background": "x", "elements": []}})
        ));
        assert!(!is_caption(&json!({"high_level_description": "x"})));
        assert!(!is_caption(
            &json!({"compositional_deconstruction": "not an object"})
        ));
        assert!(!is_caption(&json!("plain text")));
    }

    #[test]
    fn magic_prompt_caption_drops_aspect_ratio_strips_bboxes_and_canonicalizes() {
        // A real magic-prompt reply shape (sc-6519): non-schema `aspect_ratio` first, scrambled
        // top-level order, an obj element with a full-image bbox.
        let raw = json!({
            "aspect_ratio": "1:1",
            "compositional_deconstruction": {
                "background": "a snowy forest",
                "elements": [{"type": "obj", "bbox": [0, 0, 1000, 1000], "desc": "a red fox"}]
            },
            "high_level_description": "a red fox in snow"
        });
        let out = serialize_magic_prompt_caption(&raw).expect("a valid caption");
        assert_eq!(
            out,
            r#"{"high_level_description": "a red fox in snow", "compositional_deconstruction": {"background": "a snowy forest", "elements": [{"type": "obj", "desc": "a red fox"}]}}"#
        );
    }

    #[test]
    fn magic_prompt_caption_rejects_non_captions() {
        assert!(serialize_magic_prompt_caption(&json!({"high_level_description": "x"})).is_none());
        assert!(serialize_magic_prompt_caption(&json!("plain text")).is_none());
    }

    #[test]
    fn style_block_uses_photo_then_non_photo_order() {
        // A photo style block keeps the photo discriminator order; key insertion order is irrelevant.
        let photo = json!({
            "style_description": {"medium": "DSLR", "photo": "f/2.8", "aesthetics": "moody", "lighting": "golden hour"},
            "compositional_deconstruction": {"background": "snow", "elements": []}
        });
        let out = serialize_caption(&photo, true);
        assert_eq!(
            out,
            r#"{"style_description": {"aesthetics": "moody", "lighting": "golden hour", "photo": "f/2.8", "medium": "DSLR"}, "compositional_deconstruction": {"background": "snow", "elements": []}}"#
        );

        // An art_style block puts art_style AFTER medium.
        let art = json!({
            "style_description": {"art_style": "watercolor", "medium": "paint", "aesthetics": "soft", "lighting": "diffuse"},
            "compositional_deconstruction": {"background": "meadow", "elements": []}
        });
        let out = serialize_caption(&art, true);
        assert!(
            out.contains(r#""lighting": "diffuse", "medium": "paint", "art_style": "watercolor""#)
        );
    }

    #[test]
    fn user_caption_can_preserve_bboxes() {
        let caption = json!({
            "compositional_deconstruction": {
                "background": "a beach",
                "elements": [{"type": "obj", "bbox": [100, 100, 200, 200], "desc": "a shell"}]
            }
        });
        let out = serialize_caption(&caption, false);
        assert!(out.contains(r#""bbox": [100, 100, 200, 200]"#));
    }

    #[test]
    fn merge_aesthetics_text_join_rule() {
        // No existing → just the style.
        assert_eq!(merge_aesthetics_text("", "cinematic"), "cinematic");
        assert_eq!(merge_aesthetics_text("   ", "cinematic"), "cinematic");
        // Existing without end punctuation → "user words. style" (user first).
        assert_eq!(
            merge_aesthetics_text("moody and dim", "cinematic"),
            "moody and dim. cinematic"
        );
        // Existing already ending in sentence punctuation → single space.
        assert_eq!(
            merge_aesthetics_text("Soft and dreamy.", "bold ink"),
            "Soft and dreamy. bold ink"
        );
        assert_eq!(merge_aesthetics_text("Loud!", "bold"), "Loud! bold");
        assert_eq!(merge_aesthetics_text("What?", "bold"), "What? bold");
        // Empty style → trimmed existing unchanged.
        assert_eq!(merge_aesthetics_text("moody", "  "), "moody");
    }

    #[test]
    fn merge_style_into_caption_never_flips_the_discriminator() {
        let photo = merge_style_into_caption(
            &json!({
                "style_description": {"aesthetics": "", "lighting": "soft", "photo": "f/4"},
                "compositional_deconstruction": {"background": "x", "elements": []}
            }),
            "muted grain",
        );
        let style = photo
            .get("style_description")
            .and_then(Value::as_object)
            .unwrap();
        assert!(style.contains_key("photo"));
        assert!(!style.contains_key("art_style"));
        assert_eq!(
            style.get("aesthetics").and_then(Value::as_str),
            Some("muted grain")
        );

        let art = merge_style_into_caption(
            &json!({
                "style_description": {"medium": "paint", "art_style": "watercolor"},
                "compositional_deconstruction": {"background": "x", "elements": []}
            }),
            "muted grain",
        );
        let style = art
            .get("style_description")
            .and_then(Value::as_object)
            .unwrap();
        assert!(style.contains_key("art_style"));
        assert!(!style.contains_key("photo"));
    }

    #[test]
    fn merge_style_into_caption_seeds_photo_when_no_style_description() {
        // Primary flow (the BLOCKER fix): a caption with NO style_description (the user never opened
        // the optional style section) must still yield a VALID caption. There is no discriminator to
        // preserve, so a default `photo: ""` is seeded — matching the builder's setStyleEnabled
        // default and the web `injectStyleIntoCaption` — giving a valid photo-caption style block
        // (the verifier requires exactly one of photo/art_style) rather than an aesthetics-only block.
        let injected = merge_style_into_caption(
            &json!({
                "high_level_description": "a red fox",
                "compositional_deconstruction": {
                    "background": "snow",
                    "elements": [{"type": "obj", "desc": "a red fox"}]
                }
            }),
            "gentle hand-painted",
        );
        assert!(is_caption(&injected), "still a structured caption");
        let style = injected
            .get("style_description")
            .and_then(Value::as_object)
            .expect("style_description was created");
        assert_eq!(style.get("photo").and_then(Value::as_str), Some(""));
        assert!(!style.contains_key("art_style"));
        assert_eq!(
            style.get("aesthetics").and_then(Value::as_str),
            Some("gentle hand-painted")
        );
        // Serializes in canonical photo order with the seeded discriminator present.
        let out = serialize_caption(&injected, false);
        assert!(
            out.contains(
                r#""style_description": {"aesthetics": "gentle hand-painted", "photo": ""}"#
            ),
            "unexpected serialization: {out}"
        );
    }

    #[test]
    fn merge_style_into_caption_seeds_photo_when_style_block_has_no_discriminator() {
        // A style block present but carrying NEITHER photo nor art_style is the other reachable
        // invalid path: seed photo there too, without disturbing the user's other style keys.
        let injected = merge_style_into_caption(
            &json!({
                "style_description": {"lighting": "soft", "medium": "DSLR"},
                "compositional_deconstruction": {"background": "a beach", "elements": []}
            }),
            "muted film grain",
        );
        let style = injected
            .get("style_description")
            .and_then(Value::as_object)
            .unwrap();
        assert_eq!(style.get("photo").and_then(Value::as_str), Some(""));
        assert!(!style.contains_key("art_style"));
        assert_eq!(style.get("lighting").and_then(Value::as_str), Some("soft"));
        assert_eq!(style.get("medium").and_then(Value::as_str), Some("DSLR"));
    }

    #[test]
    fn merge_style_into_caption_is_noop_for_empty_style_or_non_object() {
        let caption = json!({"compositional_deconstruction": {"background": "x", "elements": []}});
        assert_eq!(merge_style_into_caption(&caption, ""), caption);
        assert_eq!(merge_style_into_caption(&caption, "   "), caption);
        assert_eq!(
            merge_style_into_caption(&json!("plain"), "x"),
            json!("plain")
        );
    }

    /// The shared cross-language golden fixtures — the SAME file `apps/web/src/ideogramCaption.test.js`
    /// reads. Embedding it here proves the Rust `merge_style_into_caption` + `serialize_caption(_, false)`
    /// emits the byte-identical serialized caption the web's `injectStyleIntoCaption` + `serializeCaption`
    /// produces, so the client inject and the server fold can never drift.
    const STYLE_INJECTION_FIXTURES: &str =
        include_str!("../../../documents/ideogram-style-injection.fixtures.json");

    #[test]
    fn style_injection_golden_fixtures_match_the_web() {
        let root: Value =
            serde_json::from_str(STYLE_INJECTION_FIXTURES).expect("fixtures parse as JSON");
        let cases = root
            .get("cases")
            .and_then(Value::as_array)
            .expect("fixtures carry a `cases` array");
        assert!(
            cases.len() >= 5,
            "expected a non-trivial fixture set, got {}",
            cases.len()
        );
        for case in cases {
            let name = case
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("<unnamed>");
            let caption = case.get("caption").expect("fixture caption");
            let style_text = case.get("styleText").and_then(Value::as_str).unwrap_or("");
            let expected = case
                .get("expectedCaption")
                .and_then(Value::as_str)
                .expect("fixture expectedCaption is a string");
            let injected = merge_style_into_caption(caption, style_text);
            assert_eq!(
                serialize_caption(&injected, false),
                expected,
                "golden fixture mismatch: {name}"
            );
            // The result is always a caption (the composition section is untouched).
            assert!(is_caption(&injected), "not a caption: {name}");
        }
    }

    #[test]
    fn emit_spacing_matches_python_json_dumps() {
        // Compact with a space after ',' and ':' — and literal (non-escaped) UTF-8.
        let value =
            json!({"compositional_deconstruction": {"background": "café — déjà", "elements": []}});
        let out = serialize_caption(&value, true);
        assert_eq!(
            out,
            r#"{"compositional_deconstruction": {"background": "café — déjà", "elements": []}}"#
        );
    }

    fn names(schema: &Value) -> Vec<&str> {
        schema["properties"]
            .as_object()
            .expect("an object schema")
            .keys()
            .map(String::as_str)
            .collect()
    }

    fn sorted(mut keys: Vec<&str>) -> Vec<&str> {
        keys.sort_unstable();
        keys
    }

    /// SW-7403: the caption decode schema names exactly the verifier's keys at every level.
    #[test]
    fn caption_reply_schema_names_the_verifier_keys() {
        let schema = caption_reply_schema();
        assert_eq!(sorted(names(&schema)), sorted(TOP_LEVEL_KEYS.to_vec()));
        assert_eq!(schema["required"], json!(["compositional_deconstruction"]));
        let styles = schema["properties"]["style_description"]["anyOf"]
            .as_array()
            .expect("two style variants");
        assert_eq!(
            sorted(names(&styles[0])),
            sorted(STYLE_KEY_ORDER_PHOTO.to_vec())
        );
        assert_eq!(styles[0]["required"], json!(["photo"]));
        assert_eq!(
            sorted(names(&styles[1])),
            sorted(STYLE_KEY_ORDER_NON_PHOTO.to_vec())
        );
        assert_eq!(styles[1]["required"], json!(["art_style"]));
        let composition = &schema["properties"]["compositional_deconstruction"];
        assert_eq!(sorted(names(composition)), vec!["background", "elements"]);
        let elements = composition["properties"]["elements"]["items"]["anyOf"]
            .as_array()
            .expect("two element variants");
        assert_eq!(
            sorted(names(&elements[0])),
            sorted(ELEMENT_KEY_ORDER_OBJ.to_vec())
        );
        assert_eq!(
            sorted(names(&elements[1])),
            sorted(ELEMENT_KEY_ORDER_TEXT.to_vec())
        );
    }

    /// SW-7403: the magic-prompt schema adds only the dropped `aspect_ratio` key and writes no
    /// style block or element palette.
    #[test]
    fn magic_prompt_reply_schema_is_the_caption_without_style_plus_aspect_ratio() {
        let schema = magic_prompt_reply_schema();
        assert_eq!(
            sorted(names(&schema)),
            sorted(vec![
                MAGIC_PROMPT_ASPECT_RATIO_KEY,
                "high_level_description",
                "compositional_deconstruction",
            ])
        );
        let elements = &schema["properties"]["compositional_deconstruction"]["properties"]
            ["elements"]["items"]["anyOf"];
        for element in elements.as_array().expect("two element variants") {
            assert!(element["properties"].get("color_palette").is_none());
        }
    }
}
