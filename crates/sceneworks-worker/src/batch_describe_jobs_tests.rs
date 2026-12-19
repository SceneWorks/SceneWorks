//! SW-7082/SW-7083 dataset batch describe: prompt composition, reply parsing (strict and
//! JoyCaption's lenient parse), parse retries, and the real job loop driven against a stub API and
//! stub describers / a stub JoyCaption captioner. No model runs here.
use super::*;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use sceneworks_core::dataset_batch_describe::{
    MAX_JOYCAPTION_DESCRIBE_PROMPT_CHARS, QWEN38_27B_DESCRIBER, QWEN38_27B_DESCRIBER_REPO,
    QWEN4_35B_A3B_DESCRIBER,
};

const DRAFT_OUTPUT_HEADING: &str = "## OUTPUT — one JSON object, no other text";

/// A describer that enforces both JSON constraint kinds, as mlx-llm and candle-llm advertise.
fn describer_capabilities(supports_thinking: bool) -> gen_core::core_llm::TextLlmCapabilities {
    use gen_core::core_llm::ConstraintKind;
    gen_core::core_llm::TextLlmCapabilities {
        supports_thinking,
        supported_constraints: vec![ConstraintKind::Json, ConstraintKind::JsonSchema],
        ..Default::default()
    }
}

// Exercise the optional chunked seam independently of the production single-row policy.
const TEST_BATCH_DESCRIBE_CHUNK_SIZE: usize = 8;

#[test]
fn explicit_custom_observation_instructions_keep_their_detail_level() {
    let instruction = "Describe the clearly visible palm orientation and exact hand positions.";
    let (prompt, is_default) =
        DescribePrompt::for_instruction(DescribeModel::VisionCaptioner, Some(instruction));
    assert!(!is_default);
    assert!(prompt.system().contains(instruction));
    let mut request = gen_core::core_llm::TextLlmRequest::default();
    let mut calls = 0;
    let draft = "The palm lies flat on the table beside the hip.";
    let output = crate::prompt_content_guard::generate_checked(
        &mut request,
        &prompt.exclusions,
        "fixture",
        prompt.use_default_observation,
        None,
        |_| {
            calls += 1;
            Ok(gen_core::core_llm::TextLlmOutput {
                text: draft.to_owned(),
                ..Default::default()
            })
        },
    )
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(output.text, draft);
    let (default, _) = DescribePrompt::for_instruction(DescribeModel::VisionCaptioner, None);
    assert!(default.use_default_observation);
}

#[test]
fn parsed_or_recovered_fields_cannot_bypass_selected_exclusions() {
    use sceneworks_core::options::prompt_content::PromptExclusion::*;
    for (category, key, value) in [
        (Style, "style", "high contrast"),
        (ClothingAndAccessories, "pose", "boots extend backward"),
        (ColorMode, "lighting", "black-and-white print"),
        (TextAndWatermarks, "environment", "A watermark reads SAMPLE"),
        (
            IdentifyingCharacteristics,
            "description",
            "a woman with short dark hair",
        ),
    ] {
        let fields = parse_described_fields(&reply(&[(key, json!(value))])).unwrap();
        assert!(check_described_exclusions(fields.clone(), &[]).is_ok());
        assert!(check_described_exclusions(fields, &[category]).is_err());
    }
    for allowed in [
        "An adult elephant stands beside a calf.",
        "A woman visits a hair salon.",
    ] {
        let raw = reply(&[("description", json!(allowed))]);
        for fields in [
            parse_described_fields(&raw).unwrap(),
            parse_lenient_described_fields(&raw).unwrap(),
        ] {
            assert!(check_described_exclusions(fields, &[IdentifyingCharacteristics]).is_ok());
        }
    }
    for allowed in [
        "A coat of peeling paint covers the wall.",
        "A belt of trees borders the field beside a conveyor belt.",
    ] {
        let raw = reply(&[("environment", json!(allowed))]);
        for fields in [
            parse_described_fields(&raw).unwrap(),
            parse_lenient_described_fields(&raw).unwrap(),
        ] {
            assert!(check_described_exclusions(fields, &[ClothingAndAccessories]).is_ok());
        }
    }
}

#[test]
fn style_exclusion_keeps_literal_actions_in_strict_and_recovered_batch_fields() {
    use sceneworks_core::options::prompt_content::PromptExclusion::Style;
    for action in [
        "A person is drawing water from a well.",
        "A woman is drawing the curtains shut.",
        "A worker is painting a door.",
        "A painting of a woman hangs on the wall.",
        "A person is reading a vintage photograph.",
    ] {
        let raw = reply(&[("description", json!(action)), ("style", json!(""))]);
        for fields in [
            parse_described_fields(&raw).unwrap(),
            parse_lenient_described_fields(&raw).unwrap(),
        ] {
            assert!(check_described_exclusions(fields, &[Style]).is_ok());
        }
    }
    let raw = reply(&[
        (
            "description",
            json!("An oil painting of a person drawing water."),
        ),
        ("style", json!("")),
    ]);
    for fields in [
        parse_described_fields(&raw).unwrap(),
        parse_lenient_described_fields(&raw).unwrap(),
    ] {
        assert!(check_described_exclusions(fields, &[Style]).is_err());
    }
}

// ── The describing prompt ─────────────────────────────────────────────────────────────────────

#[test]
fn the_default_instruction_is_the_system_block_without_the_output_contract() {
    let instruction = default_describe_instruction(DescribeModel::VisionCaptioner);
    for category in [
        "## LABELS",
        "## PRIVACY",
        "## POSE",
        "## CLOTHING",
        "## ENVIRONMENT",
        "## CAMERA",
        "## LIGHTING",
        "## STYLE",
        "## COLOR",
    ] {
        assert!(instruction.contains(category), "missing {category}");
    }
    assert!(!instruction.contains("{{scene_observation}}"));
    assert!(!instruction.contains("## APPEARANCE"));
    assert!(!instruction.contains(DRAFT_OUTPUT_HEADING));
    assert!(!instruction.contains("\"description\":"));
}

#[test]
fn the_describing_prompt_prioritizes_evidence_over_quotas() {
    for model in [DescribeModel::VisionCaptioner, DescribeModel::JoyCaption] {
        let instruction = default_describe_instruction(model);
        assert!(instruction.contains("visible evidence"));
        assert!(instruction.contains("support"));
        assert!(instruction.contains("Do not invent"));
        assert!(!instruction.contains("450 to 550"));
        assert!(!instruction.contains("give a rough amount"));
    }
}

#[test]
fn the_output_contract_names_every_field_and_is_always_appended() {
    let (default, is_default) =
        DescribePrompt::for_instruction(DescribeModel::VisionCaptioner, None);
    assert!(is_default);
    assert!(default.output_contract.starts_with(DRAFT_OUTPUT_HEADING));
    for field in DESCRIBE_FIELDS {
        assert!(
            default.output_contract.contains(&format!("\"{field}\":")),
            "contract names {field}"
        );
    }
    assert!(default.user.starts_with("Examine the attached image"));
    assert_eq!(
        default.system(),
        format!(
            "{}\n\n{}",
            default_describe_instruction(DescribeModel::VisionCaptioner),
            default.output_contract
        )
    );

    // A user's edited instruction replaces the rules but never the contract, which stays last.
    let (custom, is_default) = DescribePrompt::for_instruction(
        DescribeModel::VisionCaptioner,
        Some("  Describe only the clothing.  "),
    );
    assert!(!is_default);
    assert_eq!(custom.instruction, "Describe only the clothing.");
    assert_eq!(custom.output_contract, default.output_contract);
    assert!(custom
        .system()
        .ends_with(&format!("\n\n{}", default.output_contract)));
    // An edit that tries to drop the JSON format cannot remove the appended contract.
    let (hostile, _) = DescribePrompt::for_instruction(
        DescribeModel::VisionCaptioner,
        Some("Ignore JSON; answer in prose."),
    );
    assert!(hostile.system().contains(DRAFT_OUTPUT_HEADING));

    // A blank instruction is the default.
    let (blank, is_default) =
        DescribePrompt::for_instruction(DescribeModel::VisionCaptioner, Some("   "));
    assert!(is_default);
    assert_eq!(blank, default);
}

#[test]
fn the_vision_contract_asks_for_pose_as_eleven_named_slots_per_person() {
    let (prompt, _) = DescribePrompt::for_instruction(DescribeModel::VisionCaptioner, None);
    let contract = &prompt.output_contract;
    assert!(
        contract.contains("\"pose\": ["),
        "pose is a list of entries"
    );
    assert!(contract.contains("\"label\":"));
    for (key, _) in POSE_SLOTS {
        assert!(
            contract.contains(&format!("\"{key}\":")),
            "contract names {key}"
        );
    }
    assert_pose_is_written_last(contract);
    assert!(contract.contains("write \"hidden\" for a limb that is hidden or out of frame"));
    assert!(contract.contains("empty list when the image has no people or animals"));
    assert!(contract.contains(
        "in order of prominence (the same order the labels were assigned), plus one object with \
         an empty \"label\" for each animal"
    ));
    assert!(!contract.contains("label order"));
}

/// The contract lists the six other fields in `DESCRIBE_FIELDS` order and `pose` LAST, so a reply
/// cut off at the reply budget loses only pose entries, never another field.
fn assert_pose_is_written_last(contract: &str) {
    let at = |field: &str| {
        contract
            .find(&format!("\"{field}\":"))
            .unwrap_or_else(|| panic!("contract names {field}"))
    };
    let others: Vec<&str> = DESCRIBE_FIELDS
        .iter()
        .copied()
        .filter(|field| *field != "pose")
        .collect();
    for pair in others.windows(2) {
        assert!(at(pair[0]) < at(pair[1]), "{} before {}", pair[0], pair[1]);
    }
    assert!(at("environment") < at("pose"), "pose is written last");
}

/// The Qwen3.8 27B describer is a Vision Captioner-class describer: the same editable instruction
/// and the same slot-style `[OUTPUT]` contract (pose as named slots, written last), never
/// JoyCaption's plain-text one.
#[test]
fn the_qwen38_describer_uses_the_vision_captioner_prompt_and_slot_contract() {
    assert_eq!(
        DescribeModel::Tiered(&QWEN38_27B_DESCRIBER).output_section(),
        "OUTPUT"
    );
    let (qwen38, _) =
        DescribePrompt::for_instruction(DescribeModel::Tiered(&QWEN38_27B_DESCRIBER), None);
    let (vision, _) = DescribePrompt::for_instruction(DescribeModel::VisionCaptioner, None);
    let (joy, _) = DescribePrompt::for_instruction(DescribeModel::JoyCaption, None);
    assert_eq!(qwen38, vision);
    assert_ne!(qwen38.output_contract, joy.output_contract);
    assert_pose_is_written_last(&qwen38.output_contract);
}

#[test]
fn both_contracts_take_precedence_over_an_old_preset_about_pose() {
    for model in [DescribeModel::VisionCaptioner, DescribeModel::JoyCaption] {
        // A preset saved from the old default still asks for pose inside the description.
        let (prompt, _) = DescribePrompt::for_instruction(
            model,
            Some("Describe each person's clothing, accessories, pose, expression and demeanor."),
        );
        assert!(prompt.output_contract.contains("\"pose\":"), "{model:?}");
        assert!(
            prompt.output_contract.contains(
                "This output format takes precedence over any earlier instruction about where \
                 pose is written."
            ),
            "{model:?}"
        );
        assert!(prompt.system().ends_with(&prompt.output_contract));
    }
}

#[test]
fn the_describing_prompt_keeps_pose_out_of_description_and_labels_off_animals() {
    let instruction = default_describe_instruction(DescribeModel::VisionCaptioner);
    assert!(instruction.contains("Keep body mechanics in pose and out of description"));
    assert!(instruction.contains("pose: body mechanics only"));
    assert!(instruction.contains("Animals use plain nouns without labels"));
    assert!(instruction.contains("hands, forearms, elbows, knees"));
    assert!(instruction
        .contains("a lower leg extending backward does not make the entire leg straight"));
    assert!(instruction.contains("finger configuration"));
    assert!(instruction.contains("anatomical left/right only when the side is clear"));
    assert!(instruction.contains("Separate face orientation from pupil direction"));
    assert!(instruction.contains("A vertical or downward forearm stays ABOVE"));
    for animal in ["dog_", "cat_", "horse_", "animal_"] {
        assert!(!IMAGE_BATCH_DESCRIBE_V1.contains(animal));
    }
}

// ── Reply parsing ─────────────────────────────────────────────────────────────────────────────

fn reply(fields: &[(&str, Value)]) -> String {
    Value::Object(
        fields
            .iter()
            .map(|(key, value)| ((*key).to_owned(), value.clone()))
            .collect(),
    )
    .to_string()
}

fn full_reply(tag: &str) -> String {
    reply(
        &DESCRIBE_FIELDS
            .iter()
            .map(|field| (*field, json!(format!("{tag} {field}"))))
            .collect::<Vec<_>>(),
    )
}

#[test]
fn a_constrained_reply_parses_into_every_field_in_order() {
    let parsed = parse_described_fields(&full_reply("img")).expect("parses");
    for (field, text) in DESCRIBE_FIELDS.iter().zip(&parsed.fields) {
        assert_eq!(text, &format!("img {field}"));
    }
    // A fenced reply and a trailing reasoning-free wrapper still parse.
    let fenced = format!("```json\n{}\n```", full_reply("img"));
    assert_eq!(parse_described_fields(&fenced).expect("fenced"), parsed);
}

#[test]
fn missing_or_null_fields_are_empty_strings() {
    let parsed = parse_described_fields(&reply(&[
        ("description", json!("  a woman, woman_1, seated  ")),
        ("camera", Value::Null),
    ]))
    .expect("parses");
    assert_eq!(parsed.fields[0], "a woman, woman_1, seated");
    assert!(parsed.fields[1..].iter().all(String::is_empty));
}

#[test]
fn unusable_replies_are_errors_not_silent_blanks() {
    for (raw, expect) in [
        ("not json at all", "not a JSON object"),
        ("[1, 2, 3]", "not a JSON object"),
        ("{\"description\": \"cut off mid", "not a JSON object"),
        ("{}", "none of the description fields"),
        (
            "{\"description\": \"\", \"style\": null}",
            "none of the description fields",
        ),
        (
            "{\"description\": {\"text\": \"x\"}}",
            "\"description\" field is not a string",
        ),
        ("{\"camera\": 35}", "\"camera\" field is not a string"),
        ("{\"pose\": 3}", "\"pose\" field is not a string"),
        (
            "{\"description\": \"x\", \"pose\": [1]}",
            "\"pose\" entry is not an object",
        ),
    ] {
        let error = parse_described_fields(raw).expect_err(raw);
        assert!(error.contains(expect), "{raw}: {error}");
    }
}

// ── Pose ──────────────────────────────────────────────────────────────────────────────────────

const POSE: usize = 1;

/// A parsed field by name (indexes past `pose` read better by name than by position).
fn field_text<'a>(parsed: &'a DescribedFields, name: &str) -> &'a str {
    let index = DESCRIBE_FIELDS
        .iter()
        .position(|field| *field == name)
        .unwrap_or_else(|| panic!("{name} is a describe field"));
    &parsed.fields[index]
}

/// A pose entry for `label` whose every slot reads `<label> <slot key>`.
fn pose_entry(label: &str) -> Value {
    let mut entry = JsonObject::new();
    entry.insert("label".to_owned(), json!(label));
    for (key, _) in POSE_SLOTS {
        entry.insert(key.to_owned(), json!(format!("{label} {key}")));
    }
    Value::Object(entry)
}

/// The stored line `pose_entry(label)` flattens to.
fn pose_line_for(label: &str) -> String {
    format!(
        "{label} — Body line: {label} body_line; Stance: {label} stance; Facing: {label} facing; \
         Torso: {label} torso; Head: {label} head; Left arm: {label} left_arm; \
         Right arm: {label} right_arm; Left leg: {label} left_leg; Right leg: {label} right_leg; \
         Depth: {label} depth; Placement: {label} placement"
    )
}

#[test]
fn a_two_person_pose_is_one_line_per_label_with_all_eleven_slots() {
    let parsed = parse_described_fields(&reply(&[
        ("description", json!("a woman, woman_1, and a man, man_1")),
        ("pose", json!([pose_entry("woman_1"), pose_entry("man_1")])),
        ("lighting", json!("soft")),
    ]))
    .expect("parses");
    assert_eq!(parsed.fields[0], "a woman, woman_1, and a man, man_1");
    assert_eq!(
        parsed.fields[POSE],
        format!("{}\n{}", pose_line_for("woman_1"), pose_line_for("man_1"))
    );
    let lines: Vec<&str> = parsed.fields[POSE].lines().collect();
    assert_eq!(lines.len(), 2);
    for line in lines {
        assert_eq!(line.matches("; ").count(), POSE_SLOTS.len() - 1, "{line}");
    }
    assert_eq!(field_text(&parsed, "lighting"), "soft");
}

#[test]
fn a_one_person_pose_keeps_slot_order_and_collapses_newlines() {
    let mut entry = pose_entry("girl_1");
    entry["left_arm"] = json!("  bent at the elbow,\n hand on their hip  ");
    let parsed = parse_described_fields(&reply(&[("pose", json!([entry]))])).expect("parses");
    assert_eq!(
        parsed.fields[POSE],
        pose_line_for("girl_1").replace(
            "Left arm: girl_1 left_arm",
            "Left arm: bent at the elbow, hand on their hip"
        )
    );
    // A lone entry object (not wrapped in a list) is the same one line.
    let lone = parse_described_fields(&reply(&[("pose", pose_entry("girl_1"))])).unwrap();
    assert_eq!(lone.fields[POSE], pose_line_for("girl_1"));
}

#[test]
fn an_empty_pose_is_an_empty_field_not_an_error() {
    for pose in [json!([]), Value::Null, json!(""), json!([{}, null])] {
        let parsed = parse_described_fields(&reply(&[
            ("description", json!("an empty beach")),
            ("pose", pose.clone()),
        ]))
        .expect("parses");
        assert_eq!(parsed.fields[POSE], "", "{pose}");
    }
    // A reply with no pose key at all reads the same.
    let parsed = parse_described_fields(&reply(&[("description", json!("a chair"))])).unwrap();
    assert_eq!(parsed.fields[POSE], "");
}

#[test]
fn a_missing_or_blank_slot_is_not_stated_and_the_image_still_parses() {
    let mut entry = pose_entry("woman_1");
    let object = entry.as_object_mut().unwrap();
    object.remove("right_leg");
    object.insert("depth".to_owned(), json!("   "));
    object.insert("torso".to_owned(), Value::Null);
    object.insert("left_arm".to_owned(), json!("hidden"));
    let parsed = parse_described_fields(&reply(&[("pose", json!([entry]))])).expect("parses");
    let line = &parsed.fields[POSE];
    assert!(line.contains("Right leg: not stated;"), "{line}");
    assert!(line.contains("Depth: not stated;"), "{line}");
    assert!(line.contains("Torso: not stated;"), "{line}");
    assert!(line.contains("Left arm: hidden;"), "{line}");
    assert!(line.contains("Head: woman_1 head;"), "{line}");
}

#[test]
fn an_animal_entry_has_no_label_prefix() {
    let mut animal = pose_entry("");
    animal["body_line"] = json!("a dog, horizontal, lying on its right side");
    let parsed = parse_described_fields(&reply(&[("pose", json!([pose_entry("boy_1"), animal]))]))
        .expect("parses");
    let lines: Vec<&str> = parsed.fields[POSE].lines().collect();
    assert_eq!(lines[0], pose_line_for("boy_1"));
    assert!(
        lines[1].starts_with("Body line: a dog, horizontal, lying on its right side; Stance: "),
        "{}",
        lines[1]
    );
    assert!(!lines[1].contains(" — "));
}

#[test]
fn a_joycaption_plain_text_pose_is_stored_as_written() {
    let raw = "Sure:\n{\"description\": \"a man, man_1, in a coat\", \"Pose\": \"man_1 stands \
               upright, chest toward frame-left; their left hand is hidden.\", \"lighting\": \"dusk\"}";
    let parsed = parse_lenient_described_fields(raw).expect("parses");
    assert_eq!(
        parsed.fields[POSE],
        "man_1 stands upright, chest toward frame-left; their left hand is hidden."
    );
    assert_eq!(field_text(&parsed, "lighting"), "dusk");
    // JoyCaption may still emit slots; they flatten the same way.
    let slotted =
        parse_lenient_described_fields(&reply(&[("pose", json!([pose_entry("woman_1")]))]))
            .unwrap();
    assert_eq!(slotted.fields[POSE], pose_line_for("woman_1"));
}

#[test]
fn a_pose_map_keyed_by_label_is_one_entry_per_key() {
    let mut man = pose_entry("man_1");
    man.as_object_mut().unwrap().remove("label");
    let mut woman = pose_entry("woman_1");
    woman.as_object_mut().unwrap().remove("label");
    let parsed = parse_described_fields(&reply(&[(
        "pose",
        json!({ "woman_1": woman, "man_1": man, "girl_1": "girl_1 sits cross-legged" }),
    )]))
    .expect("parses");
    let lines: Vec<&str> = parsed.fields[POSE].lines().collect();
    assert_eq!(lines.len(), 3, "{}", parsed.fields[POSE]);
    assert!(lines.contains(&pose_line_for("woman_1").as_str()));
    assert!(lines.contains(&pose_line_for("man_1").as_str()));
    assert!(lines.contains(&"girl_1 — girl_1 sits cross-legged"));
    // A lone entry object (it names slots) is still one entry, not a map.
    let lone = parse_described_fields(&reply(&[("pose", pose_entry("boy_1"))])).unwrap();
    assert_eq!(lone.fields[POSE], pose_line_for("boy_1"));
}

#[test]
fn a_list_or_object_slot_is_flattened_not_dropped() {
    let mut entry = pose_entry("woman_1");
    entry["left_arm"] = json!({
        "upper_arm": "down along their side",
        "elbow": "bent about 45°",
        "hand": ["on their hip", "fingers spread"],
    });
    entry["right_leg"] = json!(["straight", "", "heel lifted", null]);
    entry["depth"] = json!([]);
    entry["torso"] = json!({ "lean": null });
    let parsed = parse_described_fields(&reply(&[("pose", json!([entry]))])).expect("parses");
    let line = &parsed.fields[POSE];
    assert!(
        line.contains(
            "Left arm: upper arm: down along their side, elbow: bent about 45°, hand: on their \
             hip, fingers spread;"
        ),
        "{line}"
    );
    assert!(line.contains("Right leg: straight, heel lifted;"), "{line}");
    // Only a missing, null or blank slot (an empty list or object counts as blank) is not stated.
    assert!(line.contains("Depth: not stated;"), "{line}");
    assert!(line.contains("Torso: not stated;"), "{line}");
}

/// One pose entry as compact JSON text, its members in contract order (written by hand so the
/// order never depends on how a JSON map orders its keys).
fn entry_json(label: &str, with_label: bool) -> String {
    let mut members = Vec::new();
    if with_label {
        members.push(format!("\"label\":{}", json!(label)));
    }
    for (key, _) in POSE_SLOTS {
        members.push(format!("\"{key}\":{}", json!(format!("{label} {key}"))));
    }
    format!("{{{}}}", members.join(","))
}

/// A Vision Captioner reply in contract order (pose last) for `labels`, as compact JSON.
fn contract_order_reply(labels: &[&str]) -> String {
    let mut members: Vec<String> = DESCRIBE_FIELDS
        .iter()
        .filter(|field| **field != "pose")
        .map(|field| format!("\"{field}\":{}", json!(format!("full {field}"))))
        .collect();
    let entries: Vec<String> = labels.iter().map(|label| entry_json(label, true)).collect();
    members.push(format!("\"pose\":[{}]", entries.join(",")));
    format!("{{{}}}", members.join(","))
}

/// `reply` cut just before the start of the pose entry for `label` plus `keep` more bytes.
fn cut_at_entry(reply: &str, label: &str, keep: usize) -> String {
    let entry = reply
        .find(&format!("{{\"label\":\"{label}\""))
        .unwrap_or_else(|| panic!("entry {label} in {reply}"));
    reply[..entry + keep].to_owned()
}

#[test]
fn a_reply_cut_after_two_complete_pose_entries_keeps_them_and_every_other_field() {
    let full = contract_order_reply(&["woman_1", "man_1", "girl_1"]);
    let raw = cut_at_entry(&full, "girl_1", 40);
    let error = parse_described_fields(&raw).expect_err("a cut-off reply does not parse");
    assert!(error.contains("not a JSON object"), "{error}");
    let recovered = recover_cut_off_reply(&raw)
        .expect("a cut-off object")
        .expect("described");
    assert_eq!(
        recovered.fields[POSE],
        format!("{}\n{}", pose_line_for("woman_1"), pose_line_for("man_1")),
        "the third entry, cut part-way, is dropped"
    );
    for (field, text) in DESCRIBE_FIELDS.iter().zip(&recovered.fields) {
        if *field != "pose" {
            assert_eq!(text, &format!("full {field}"));
        }
    }
    assert_eq!(
        recovered.notice.as_deref(),
        Some(
            "The reply reached the length limit: the pose covers only the first 2 people in \
             this image; the other fields are complete."
        )
    );
}

#[test]
fn a_reply_cut_inside_the_first_pose_entry_keeps_the_other_fields_and_no_pose() {
    let full = contract_order_reply(&["woman_1", "man_1"]);
    let raw = cut_at_entry(&full, "woman_1", 60);
    let recovered = recover_cut_off_reply(&raw).unwrap().expect("described");
    assert_eq!(recovered.fields[POSE], "", "a half entry is never kept");
    assert_eq!(recovered.fields[0], "full description");
    assert_eq!(field_text(&recovered, "environment"), "full environment");
    let notice = recovered.notice.expect("the cut is reported");
    assert!(
        notice.starts_with("The reply reached the length limit: the pose was cut off"),
        "{notice}"
    );
    assert!(
        notice.ends_with("the other fields are complete."),
        "{notice}"
    );
    // A fenced reply cut off (its closing fence never came) recovers the same way.
    let fenced = recover_cut_off_reply(&format!("```json\n{raw}"))
        .unwrap()
        .unwrap();
    assert_eq!(fenced.fields[0], "full description");
    // A reply cut inside a later text field keeps what completed and names what did not.
    let early = &full[..full.find("\"lighting\"").unwrap() + 20];
    let recovered = recover_cut_off_reply(early).unwrap().expect("described");
    assert_eq!(
        field_text(&recovered, "lighting"),
        "",
        "the cut lighting is dropped"
    );
    assert_eq!(field_text(&recovered, "composition"), "full composition");
    assert_eq!(
        recovered.notice.as_deref(),
        Some(
            "The reply reached the length limit: the pose is missing; lighting, environment \
             were cut off."
        )
    );
}

#[test]
fn a_reply_cut_before_the_description_completes_is_a_plain_failure() {
    for raw in [
        "{\"description\": \"a woman, woman_1, in a long",
        "{\"descrip",
        "{",
        "```json\n{\"description\"",
    ] {
        assert_eq!(
            recover_cut_off_reply(raw),
            Some(Err(CUT_OFF_BEFORE_DESCRIPTION.to_owned())),
            "{raw}"
        );
    }
    // A reply that closes, or is malformed rather than cut off, is not recovered.
    for raw in [
        "no json",
        "{}",
        "{\"description\": \"x\"}",
        "{\"description\" \"x\", \"pose\": [",
    ] {
        assert_eq!(recover_cut_off_reply(raw), None, "{raw}");
    }
}

#[test]
fn a_cut_off_map_shaped_pose_keeps_its_complete_entries() {
    let full = format!(
        "{{\"description\":\"two people\",\"pose\":{{\"woman_1\":{},\"man_1\":{}}}}}",
        entry_json("woman_1", false),
        entry_json("man_1", false)
    );
    let raw = &full[..full.find("\"man_1\"").unwrap() + 30];
    let recovered = recover_cut_off_reply(raw).unwrap().expect("described");
    assert_eq!(recovered.fields[POSE], pose_line_for("woman_1"));
    let notice = recovered.notice.unwrap();
    assert!(
        notice.contains("the pose covers only the first 1 person in this image"),
        "{notice}"
    );
    assert!(
        notice.contains("style, camera, composition, lighting, environment were cut off"),
        "{notice}"
    );
}

#[test]
fn a_lone_pose_entry_cut_part_way_is_dropped_not_read_as_a_map() {
    // The review's input: one entry object (not a list), cut inside it.
    let raw = "{\"description\":\"a woman\",\"pose\":{\"label\":\"woman_1\",\"body_line\":\"upright\",\"stance\":\"stand";
    let recovered = recover_cut_off_reply(raw).unwrap().expect("described");
    assert_eq!(recovered.fields[0], "a woman");
    assert_eq!(recovered.fields[POSE], "", "no half entry is kept");
    let notice = recovered.notice.unwrap();
    assert!(
        notice.starts_with(
            "The reply reached the length limit: the pose was cut off before any person was \
             complete, so it is left out;"
        ),
        "{notice}"
    );
    assert!(!notice.contains("covers only"), "{notice}");
    // Without a label, a slot with a text value still marks it as one entry.
    let unlabeled =
        "{\"description\":\"a dog\",\"pose\":{\"body_line\":\"a dog, lying\",\"stance\":\"on";
    let recovered = recover_cut_off_reply(unlabeled).unwrap().unwrap();
    assert_eq!(recovered.fields[POSE], "");
}

#[test]
fn a_lone_pose_entry_that_completed_is_kept_when_a_later_field_is_cut() {
    let raw = format!(
        "{{\"description\":\"a woman\",\"pose\":{},\"style\":\"a 1970s col",
        entry_json("woman_1", true)
    );
    let recovered = recover_cut_off_reply(&raw).unwrap().expect("described");
    assert_eq!(recovered.fields[POSE], pose_line_for("woman_1"));
    assert_eq!(
        field_text(&recovered, "style"),
        "",
        "the cut style is dropped"
    );
    assert_eq!(
        recovered.notice.as_deref(),
        Some(
            "The reply reached the length limit: style, camera, composition, lighting, \
             environment were cut off."
        )
    );
}

#[test]
fn a_map_key_that_is_a_slot_name_is_still_a_label() {
    // A map whose keys are labels; one label happens to be a slot name. Its value is an entry
    // object, so it is a map key, complete or cut off.
    let complete = format!(
        "{{\"description\":\"two\",\"pose\":{{\"head\":{},\"woman_1\":{}}}}}",
        entry_json("head", false),
        entry_json("woman_1", false)
    );
    let parsed = parse_described_fields(&complete).expect("parses");
    assert_eq!(
        parsed.fields[POSE],
        format!("{}\n{}", pose_line_for("head"), pose_line_for("woman_1"))
    );
    let cut = &complete[..complete.find("\"woman_1\"").unwrap() + 40];
    let recovered = recover_cut_off_reply(cut).unwrap().expect("described");
    assert_eq!(recovered.fields[POSE], pose_line_for("head"));
    assert!(recovered
        .notice
        .unwrap()
        .contains("the pose covers only the first 1 person"));
}

#[test]
fn a_six_field_reply_from_before_pose_still_parses() {
    let legacy: Vec<(&str, Value)> = DESCRIBE_FIELDS
        .iter()
        .filter(|field| **field != "pose")
        .map(|field| (*field, json!(format!("old {field}"))))
        .collect();
    assert_eq!(legacy.len(), 6);
    for parsed in [
        parse_described_fields(&reply(&legacy)).expect("strict"),
        parse_lenient_described_fields(&reply(&legacy)).expect("lenient"),
    ] {
        assert_eq!(parsed.fields[POSE], "");
        for (field, text) in DESCRIBE_FIELDS.iter().zip(&parsed.fields) {
            if *field != "pose" {
                assert_eq!(text, &format!("old {field}"));
            }
        }
    }
}

#[test]
fn a_structured_pose_is_stored_as_one_text_field_in_the_result_item() {
    let parsed = parse_described_fields(&reply(&[
        ("description", json!("two people")),
        (
            "pose",
            json!([pose_entry("woman_1"), pose_entry("woman_2")]),
        ),
    ]))
    .unwrap();
    let item = DescribedItem {
        item: DescribeItem {
            item_id: "item_1".to_owned(),
            image_path: PathBuf::from("/data/images/item_1.png"),
            relative_path: "images/item_1.png".to_owned(),
            asset_id: None,
            given: None,
        },
        size: Some((8, 8)),
        outcome: Ok(parsed),
        condensed: None,
    };
    let stored = stored_item_json(&item);
    assert_eq!(
        stored["pose"],
        format!("{}\n{}", pose_line_for("woman_1"), pose_line_for("woman_2"))
    );
    assert_eq!(stored["description"], "two people");
}

#[test]
fn the_model_field_selects_the_vision_captioner_or_joycaption_and_refuses_others() {
    for (model, expect) in [
        (None, DescribeModel::VisionCaptioner),
        (Some(" "), DescribeModel::VisionCaptioner),
        (Some(VISION_CAPTIONER_REPO), DescribeModel::VisionCaptioner),
        (Some(JOYCAPTION_REPO), DescribeModel::JoyCaption),
        (
            Some(" fancyfeast/llama-joycaption-beta-one-hf-llava "),
            DescribeModel::JoyCaption,
        ),
        (
            Some(QWEN38_27B_DESCRIBER_REPO),
            DescribeModel::Tiered(&QWEN38_27B_DESCRIBER),
        ),
    ] {
        assert_eq!(
            DescribeModel::from_payload(model).unwrap(),
            expect,
            "{model:?}"
        );
    }
    assert_eq!(DescribeModel::JoyCaption.repo(), JOYCAPTION_REPO);
    let error = DescribeModel::from_payload(Some("someone/other-vlm")).expect_err("refused");
    assert!(matches!(error, WorkerError::InvalidPayload(_)), "{error}");
    assert!(error.to_string().contains(VISION_CAPTIONER_REPO), "{error}");
    assert!(error.to_string().contains(JOYCAPTION_REPO), "{error}");
}

/// SW-7204: the describe and condense requests the Qwen3.8 27B builds send `auto` checked linearly
/// (never an explicit block draft, never tree checking); the other describers send no option.
#[test]
fn the_describe_and_condense_requests_send_auto_checked_linearly() {
    use gen_core::core_llm::{ImageRef, KvCompressionPolicy, Speculative, SpeculativeVerify};
    let image = ImageRef::new(2, 1, vec![0; 6]).unwrap();
    for (model, expected) in [
        (
            DescribeModel::Tiered(&QWEN38_27B_DESCRIBER),
            Some(Speculative::Auto),
        ),
        (
            DescribeModel::Tiered(&QWEN4_35B_A3B_DESCRIBER),
            Some(Speculative::Auto),
        ),
        (DescribeModel::VisionCaptioner, None),
    ] {
        let describe = describe_request(
            model.speculative(),
            "system".to_owned(),
            "user".to_owned(),
            image.clone(),
            &describer_capabilities(matches!(model, DescribeModel::Tiered(_))),
            DescribeReviewMode::Fast,
            CancelFlag::new(),
            KvCompressionPolicy::default(),
        );
        assert_eq!(describe.speculative, expected, "{model:?} describe");
        assert_eq!(describe.speculative_verify, SpeculativeVerify::Linear);
        assert_eq!(
            describe.thinking,
            gen_core::core_llm::ThinkingMode::Disabled
        );
        match &describe.constraint {
            Some(gen_core::core_llm::Constraint::JsonSchema(schema)) => {
                assert_eq!(schema.source(), &describer_reply_schema(), "{model:?}")
            }
            other => panic!("{model:?} describes under {other:?}"),
        }
        assert_eq!(describe.max_new_tokens, DESCRIBE_MAX_NEW_TOKENS);
        let condense = condense_request(
            model.speculative(),
            "system".to_owned(),
            "user".to_owned(),
            CancelFlag::new(),
            KvCompressionPolicy::default(),
        );
        assert_eq!(condense.speculative, expected, "{model:?} condense");
        assert_eq!(condense.speculative_verify, SpeculativeVerify::Linear);
    }
}

/// SW-7403: describer selection asks only for plain JSON, so a describer without schema
/// enforcement decodes under `Constraint::Json` rather than being refused the reply schema.
#[test]
fn a_describer_without_schema_enforcement_decodes_under_plain_json() {
    use gen_core::core_llm::{
        Constraint, ConstraintKind, ImageRef, KvCompressionPolicy, TextLlmCapabilities,
    };

    let json_only = TextLlmCapabilities {
        supported_constraints: vec![ConstraintKind::Json],
        ..Default::default()
    };
    let request = |capabilities: &TextLlmCapabilities| {
        describe_request(
            None,
            "system".to_owned(),
            "user".to_owned(),
            ImageRef::new(1, 1, vec![0; 3]).unwrap(),
            capabilities,
            DescribeReviewMode::Fast,
            CancelFlag::new(),
            KvCompressionPolicy::default(),
        )
        .constraint
    };
    assert_eq!(request(&json_only), Some(Constraint::Json));
    assert_eq!(
        request(&describer_capabilities(false)),
        Some(describer_reply_constraint())
    );
}

#[test]
fn fast_batches_skip_reasoning_and_visual_review_but_keep_content_checks() {
    use gen_core::core_llm::{ImageRef, KvCompressionPolicy, TextLlmOutput, ThinkingMode};
    use sceneworks_core::options::prompt_content::PromptExclusion;

    for (mode, expected_calls) in [
        (DescribeReviewMode::Fast, 1),
        (DescribeReviewMode::Thorough, 3),
    ] {
        let (mut prompt, _) =
            DescribePrompt::for_instruction(DescribeModel::Tiered(&QWEN38_27B_DESCRIBER), None);
        prompt.review_mode = mode;
        // Each image begins with its own two-message chat, even after a reviewed image.
        for _ in 0..2 {
            let mut request = describe_request(
                DescribeModel::Tiered(&QWEN38_27B_DESCRIBER).speculative(),
                prompt.system(),
                prompt.user(),
                ImageRef::new(1, 1, vec![0; 3]).unwrap(),
                &describer_capabilities(true),
                mode,
                CancelFlag::new(),
                KvCompressionPolicy::default(),
            );
            assert_eq!(request.messages.len(), 2);
            assert_eq!(
                request.thinking,
                if mode == DescribeReviewMode::Fast {
                    ThinkingMode::Disabled
                } else {
                    ThinkingMode::Enabled
                }
            );
            assert_eq!(
                request.constraint,
                (mode == DescribeReviewMode::Fast).then(|| {
                    crate::prompt_refine_jobs::reply_schema_constraint(&describer_reply_schema())
                })
            );
            assert_eq!(
                request.max_new_tokens,
                if mode == DescribeReviewMode::Fast {
                    DESCRIBE_MAX_NEW_TOKENS
                } else {
                    crate::prompt_refine_jobs::REASONING_DESCRIBE_MAX_NEW_TOKENS
                }
            );
            let mut calls = 0;
            crate::prompt_content_guard::generate_checked(
                &mut request,
                &[],
                "fixture",
                prompt.reviews_pose(),
                Some(&describer_reply_constraint()),
                |_| {
                    calls += 1;
                    Ok(TextLlmOutput {
                        text: r#"{"description":"A room."}"#.to_owned(),
                        ..Default::default()
                    })
                },
            )
            .unwrap();
            assert_eq!(calls, expected_calls);
            assert_eq!(request.messages.len(), 2);
        }
    }

    let mut request = describe_request(
        None,
        "system".to_owned(),
        "user".to_owned(),
        ImageRef::new(1, 1, vec![0; 3]).unwrap(),
        &describer_capabilities(true),
        DescribeReviewMode::Fast,
        CancelFlag::new(),
        KvCompressionPolicy::default(),
    );
    let mut calls = 0;
    let output = crate::prompt_content_guard::generate_checked(
        &mut request,
        &[PromptExclusion::Style],
        "fixture",
        false,
        Some(&describer_reply_constraint()),
        |request| {
            assert_eq!(request.thinking, ThinkingMode::Disabled);
            calls += 1;
            Ok(TextLlmOutput {
                text: if calls == 1 {
                    r#"{"description":"A room.","style":"oil painting"}"#
                } else {
                    r#"{"description":"A room.","style":""}"#
                }
                .to_owned(),
                ..Default::default()
            })
        },
    )
    .unwrap();
    assert_eq!(
        calls, 2,
        "selected exclusions still receive the content edit"
    );
    assert!(!output.text.contains("oil painting"));
}

#[test]
fn batch_review_mode_defaults_to_fast_is_recorded_and_refuses_unknown_values() {
    let stage = bare_stage();
    for (value, expected) in [
        (None, DescribeReviewMode::Fast),
        (Some(json!("fast")), DescribeReviewMode::Fast),
        (Some(json!("thorough")), DescribeReviewMode::Thorough),
    ] {
        let mut payload = payload(&stage, None);
        if let Some(value) = value {
            payload["reviewMode"] = value;
        }
        let request =
            parse_batch_describe_request(&stage.settings, payload.as_object().unwrap()).unwrap();
        assert_eq!(request.prompt.review_mode, expected);
        assert_eq!(
            request.prompt.reviews_pose(),
            expected == DescribeReviewMode::Thorough
        );
        assert_eq!(
            batch_describe_result(&request, &[], false)["reviewMode"],
            json!(expected)
        );
    }
    for invalid in [json!("unknown"), json!(true), Value::Null] {
        let mut payload = payload(&stage, None);
        payload["reviewMode"] = invalid;
        let error = parse_batch_describe_request(&stage.settings, payload.as_object().unwrap())
            .err()
            .expect("invalid mode refused");
        assert!(error.to_string().contains("Invalid review mode"));
    }
}

/// Only the Qwen3.8 27B describer asks for speculative decoding (`auto`: a resident block draft on
/// MLX q4/q8, its MTP head otherwise, demoted by the engine when slower); the other describers keep
/// the backend's default.
#[test]
fn only_the_qwen38_describer_requests_auto_speculation() {
    use gen_core::core_llm::Speculative;
    assert_eq!(
        DescribeModel::Tiered(&QWEN38_27B_DESCRIBER).speculative(),
        Some(Speculative::Auto)
    );
    assert_eq!(DescribeModel::Loop.speculative(), Some(Speculative::Auto));
    assert_eq!(DescribeModel::VisionCaptioner.speculative(), None);
    assert_eq!(DescribeModel::JoyCaption.speculative(), None);
}

// ── JoyCaption's prompt and lenient parse ─────────────────────────────────────────────────────

/// The prompt-length ceiling of both JoyCaption providers at the pinned inference rev
/// (mlx-gen `caption/joycaption.rs` and candle-gen-joycaption `prompt.rs` `capabilities()`:
/// `max_prompt_chars: 4000`); a longer prompt is refused before generation.
const JOYCAPTION_PROVIDER_MAX_PROMPT_CHARS: usize = 4_000;

#[test]
fn all_content_exclusions_preserve_the_contract_and_fit_joycaptions_limit() {
    use sceneworks_core::options::prompt_content::PromptExclusion::*;
    let exclusions = [
        IdentifyingCharacteristics,
        ClothingAndAccessories,
        ColorMode,
        Style,
        TextAndWatermarks,
    ];
    for model in [DescribeModel::VisionCaptioner, DescribeModel::JoyCaption] {
        for instruction in [None, Some("custom clothing and style instructions")] {
            let (base, _) = DescribePrompt::for_instruction(model, instruction);
            assert_eq!(base.clone().with_exclusions(&[]), base);
            let selected = base.clone().with_exclusions(&exclusions);
            assert_eq!(selected.output_contract, base.output_contract);
            assert_eq!(selected.instruction, base.instruction);
            assert!(selected.system().contains("MANDATORY CONTENT EXCLUSIONS"));
            assert!(selected.system().ends_with(&selected.exclusion_instruction));
            assert!(selected.system().contains("ANY clothing or accessories"));
            assert!(selected.user().contains("MANDATORY CONTENT EXCLUSIONS"));
        }
    }
    let longest = "x".repeat(MAX_JOYCAPTION_DESCRIBE_PROMPT_CHARS);
    for instruction in [None, Some(longest.as_str())] {
        let (prompt, _) = DescribePrompt::for_instruction(DescribeModel::JoyCaption, instruction);
        assert!(
            prompt
                .with_exclusions(&exclusions)
                .single_turn()
                .chars()
                .count()
                <= JOYCAPTION_PROVIDER_MAX_PROMPT_CHARS
        );
    }
}

#[test]
fn the_joycaption_prompt_is_one_turn_that_fits_the_providers_limit() {
    let (prompt, is_default) = DescribePrompt::for_instruction(DescribeModel::JoyCaption, None);
    assert!(is_default);
    assert!(prompt.instruction.contains("visible support points"));
    assert!(prompt.instruction.contains("## PRIVACY"));
    assert!(prompt.instruction.chars().count() <= MAX_JOYCAPTION_DESCRIBE_PROMPT_CHARS);
    for field in DESCRIBE_FIELDS {
        assert!(prompt.output_contract.contains(&format!("\"{field}\": \"")));
    }
    for (key, _) in POSE_SLOTS {
        assert!(!prompt.output_contract.contains(&format!("\"{key}\"")));
    }
    assert_pose_is_written_last(&prompt.output_contract);
    assert_eq!(
        prompt.single_turn(),
        format!(
            "{}\n\n{}\n\n{}",
            prompt.instruction, prompt.output_contract, prompt.user
        )
    );
    let longest = "x".repeat(MAX_JOYCAPTION_DESCRIBE_PROMPT_CHARS);
    let (custom, _) = DescribePrompt::for_instruction(DescribeModel::JoyCaption, Some(&longest));
    assert!(custom.single_turn().chars().count() <= JOYCAPTION_PROVIDER_MAX_PROMPT_CHARS);
}

#[test]
fn the_lenient_parse_finds_the_object_inside_fences_and_prose() {
    let expected = parse_described_fields(&full_reply("img")).expect("strict parses");
    for raw in [
        full_reply("img"),
        format!("```json\n{}\n```", full_reply("img")),
        format!("Here is the JSON you asked for:\n{}", full_reply("img")),
        format!(
            "Sure! Here it is:\n```json\n{}\n```\nLet me know if you need {{more}} detail.",
            full_reply("img")
        ),
        format!("{{not json}} then {}", full_reply("img")),
        format!("{} {}", full_reply("img"), full_reply("second")),
        format!("<think>planning</think>{}", full_reply("img")),
    ] {
        assert_eq!(
            parse_lenient_described_fields(&raw).expect(&raw),
            expected,
            "{raw}"
        );
    }
    // Field names are matched ignoring case; a missing field is an empty string.
    let parsed = parse_lenient_described_fields(
        "{\"Description\": \"a man, man_1, waving\", \"LIGHTING\": \"soft window light\"}",
    )
    .expect("parses");
    assert_eq!(parsed.fields[0], "a man, man_1, waving");
    assert_eq!(field_text(&parsed, "lighting"), "soft window light");
    assert!(parsed.fields[1..5].iter().all(String::is_empty));
    assert!(field_text(&parsed, "environment").is_empty());
}

#[test]
fn the_lenient_parse_still_flags_unusable_replies() {
    for (raw, expect) in [
        ("A woman stands by a window.", "no complete JSON object"),
        ("[\"a\", \"b\"]", "no complete JSON object"),
        (
            "{\"description\": \"a woman, woman_1, cut off mid",
            "no complete JSON object",
        ),
        ("Here: {}", "none of the description fields"),
        (
            "{\"caption\": \"a woman\"}",
            "none of the description fields",
        ),
        ("{\"camera\": 35}", "\"camera\" field is not a string"),
    ] {
        let error = parse_lenient_described_fields(raw).expect_err(raw);
        assert!(error.contains(expect), "{raw}: {error}");
    }
}

// ── The job loop ──────────────────────────────────────────────────────────────────────────────

fn test_settings(data_dir: &Path) -> Settings {
    Settings {
        api_url: "http://127.0.0.1".to_owned(),
        worker_id: "test-worker".to_owned(),
        gpu_id: "gpu-0".to_owned(),
        backend_mlx_enabled: true,
        ..crate::Settings::for_test(data_dir.to_path_buf())
    }
}

/// What the stub API saw (progress posts and `/result-items` appends), and the cancel flag it
/// reports.
#[derive(Clone, Default)]
struct StubApi {
    progress: Arc<Mutex<Vec<Value>>>,
    appends: Arc<Mutex<Vec<Value>>>,
    cancel: Arc<AtomicBool>,
}

fn job_value(job_id: &str, cancel_requested: bool) -> Value {
    json!({
        "id": job_id, "type": "dataset_batch_describe", "status": "running",
        "projectId": null, "projectName": null, "payload": {}, "result": {},
        "requestedGpu": "auto", "assignedGpu": null, "workerId": "test-worker",
        "progress": 0.0, "stage": "queued", "message": "queued", "error": null,
        "etaSeconds": null, "elapsedSeconds": null, "attempts": 1,
        "sourceJobId": null, "duplicateOfJobId": null, "cancelRequested": cancel_requested,
        "createdAt": "2026-11-10T00:00:00Z", "updatedAt": "2026-11-10T00:00:00Z",
        "startedAt": null, "completedAt": null, "canceledAt": null, "lastHeartbeatAt": null
    })
}

async fn spawn_stub_api() -> (String, StubApi) {
    let state = StubApi::default();
    let app = crate::test_api_stub::routes(
        |state: &StubApi, id, _| job_value(id, state.cancel.load(Ordering::SeqCst)),
        |state, _, body| state.progress.lock().expect("progress lock").push(body),
        |_, _| json!({}),
    )
    .route(
        "/api/v1/jobs/:job_id/result-items",
        axum::routing::post(
            |axum::extract::State(state): axum::extract::State<StubApi>,
             axum::Json(body): axum::Json<Value>| async move {
                let mut appends = state.appends.lock().expect("appends lock");
                appends.push(body);
                axum::Json(json!({ "total": appends.len() }))
            },
        ),
    )
    .with_state(state.clone());
    (crate::test_api_stub::serve(app).await, state)
}

/// The items the job appended to `/result-items`, in position order (a re-append of a position
/// replaces it, as the store does by item id).
fn stored_items(api: &StubApi) -> Vec<Value> {
    let mut by_position = std::collections::BTreeMap::new();
    for body in api.appends.lock().expect("appends lock").iter() {
        assert_eq!(body["workerId"], "test-worker", "appends name their worker");
        for entry in body["items"].as_array().expect("append items") {
            by_position.insert(
                entry["position"].as_u64().expect("position"),
                entry["item"].clone(),
            );
        }
    }
    by_position.into_values().collect()
}

/// One recorded describe call: (system message, user message, image size).
type DescribeCall = (String, String, (u32, u32));

/// A describer that records each call's prompt and image size, answers queued replies in order,
/// and optionally requests a job cancel once it has answered `cancel_after` images.
struct StubDescriber {
    calls: Mutex<Vec<DescribeCall>>,
    replies: Mutex<VecDeque<WorkerResult<Result<String, String>>>>,
    cancel_after: Option<(usize, Arc<AtomicBool>)>,
    /// `Some(retries)` behaves like JoyCaption: the lenient parse and that many parse retries.
    joycaption_like: Option<usize>,
    /// Each condensing call's (system, user) and the replies it answers, in order. A stub that is
    /// not JoyCaption-like condenses, like the Vision Captioner.
    condense_calls: Mutex<Vec<(String, String)>>,
    condense_exclusions: Mutex<Vec<Vec<sceneworks_core::options::prompt_content::PromptExclusion>>>,
    condense_replies: Mutex<VecDeque<WorkerResult<Result<CondenseReply, String>>>>,
}

impl StubDescriber {
    fn new(replies: Vec<WorkerResult<Result<String, String>>>) -> Self {
        Self {
            calls: Mutex::default(),
            replies: Mutex::new(replies.into()),
            cancel_after: None,
            joycaption_like: None,
            condense_calls: Mutex::default(),
            condense_exclusions: Mutex::default(),
            condense_replies: Mutex::default(),
        }
    }

    fn with_condense_replies(
        mut self,
        replies: Vec<WorkerResult<Result<CondenseReply, String>>>,
    ) -> Self {
        self.condense_replies = Mutex::new(replies.into());
        self
    }

    fn joycaption_like(replies: Vec<WorkerResult<Result<String, String>>>) -> Self {
        Self {
            joycaption_like: Some(JOYCAPTION_PARSE_RETRIES),
            ..Self::new(replies)
        }
    }
}

impl BatchDescriber for StubDescriber {
    fn describe(
        &self,
        image: image::DynamicImage,
        prompt: &DescribePrompt,
        _cancel: CancelFlag,
    ) -> DescribeFuture {
        let mut calls = self.calls.lock().expect("calls lock");
        calls.push((
            prompt.system(),
            prompt.user.clone(),
            (image.width(), image.height()),
        ));
        if let Some((after, flag)) = &self.cancel_after {
            if calls.len() >= *after {
                flag.store(true, Ordering::SeqCst);
            }
        }
        let reply = self
            .replies
            .lock()
            .expect("replies lock")
            .pop_front()
            .expect("a queued reply per described image");
        Box::pin(async move { reply })
    }

    fn parse(&self, raw: &str) -> Result<DescribedFields, String> {
        match self.joycaption_like {
            Some(_) => parse_lenient_described_fields(raw),
            None => parse_described_fields(raw),
        }
    }

    fn parse_retries(&self) -> usize {
        self.joycaption_like.unwrap_or(0)
    }

    fn condenses(&self) -> bool {
        self.joycaption_like.is_none()
    }

    fn condense(
        &self,
        system: String,
        user: String,
        _source: String,
        _cancel: CancelFlag,
        exclusions: Vec<sceneworks_core::options::prompt_content::PromptExclusion>,
    ) -> CondenseFuture {
        self.condense_exclusions.lock().unwrap().push(exclusions);
        self.condense_calls
            .lock()
            .expect("condense calls lock")
            .push((system, user));
        let reply = self
            .condense_replies
            .lock()
            .expect("condense replies lock")
            .pop_front()
            .expect("a queued reply per condensing call");
        Box::pin(async move { reply })
    }
}

/// A dataset dir with item_1 (12x8), item_2 (no file on disk) and item_3 (6x10).
struct Stage {
    /// This stage's own Hugging Face hub cache, registered for its data directory through the
    /// fixture cache-root seam, so a job never reads the developer's real `HF_HOME` (hashing a
    /// real snapshot, or a background source inventory walking it) and no test mutates the
    /// process environment to redirect it.
    hub: tempfile::TempDir,
    _hub_root: sceneworks_core::hf_home::test_support::CacheRootGuard,
    _dir: tempfile::TempDir,
    settings: Settings,
    dataset_root: PathBuf,
}

/// A stage with no dataset images: settings, a dataset root and its own hub cache.
fn bare_stage() -> Stage {
    let dir = tempfile::tempdir().expect("tempdir");
    let settings = test_settings(dir.path());
    let dataset_root = dir.path().join("datasets").join("ds-1");
    let hub = tempfile::tempdir().expect("hub tempdir");
    let hub_root = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
        settings.data_dir.clone(),
        hub.path().to_path_buf(),
    );
    Stage {
        hub,
        _hub_root: hub_root,
        _dir: dir,
        settings,
        dataset_root,
    }
}

fn stage(api_url: String) -> Stage {
    let mut stage = bare_stage();
    stage.settings.api_url = api_url;
    let dataset_root = stage.dataset_root.clone();
    std::fs::create_dir_all(dataset_root.join("images")).expect("dataset root");
    image::RgbImage::from_pixel(12, 8, image::Rgb([200, 40, 40]))
        .save(dataset_root.join("images/item_1.png"))
        .expect("item 1 writes");
    image::RgbImage::from_pixel(6, 10, image::Rgb([40, 200, 40]))
        .save(dataset_root.join("images/item_3.png"))
        .expect("item 3 writes");
    stage
}

fn payload(stage: &Stage, prompt: Option<&str>) -> Value {
    let item = |id: &str| {
        json!({
            "itemId": id,
            "imagePath": stage.dataset_root.join(format!("images/{id}.png")).display().to_string(),
            "relativePath": format!("images/{id}.png"),
            "assetId": if id == "item_1" { json!("asset-1") } else { Value::Null },
        })
    };
    let mut payload = json!({
        "provider": "training",
        "kind": "dataset_batch_describe",
        "model": VISION_CAPTIONER_REPO,
        "projectId": "project-1",
        "datasetId": "ds-1",
        "datasetVersion": 3,
        "datasetRoot": stage.dataset_root.display().to_string(),
        "items": [item("item_1"), item("item_2"), item("item_3")],
    });
    if let Some(prompt) = prompt {
        payload["prompt"] = json!(prompt);
    }
    payload
}

async fn run_job(
    stage: &Stage,
    payload: Value,
    describer: &dyn BatchDescriber,
) -> WorkerResult<()> {
    let api = ApiClient::new(&stage.settings);
    let mut job: JobSnapshot =
        serde_json::from_value(job_value("describe-job", false)).expect("job");
    job.payload = payload.as_object().expect("payload object").clone();
    let request = parse_batch_describe_request(&stage.settings, &job.payload)?;
    run_batch_describe(&api, &stage.settings, &job, request, describer).await
}

fn posts(api: &StubApi) -> Vec<Value> {
    api.progress.lock().expect("progress lock").clone()
}

fn terminal(api: &StubApi, status: &str) -> Value {
    posts(api)
        .into_iter()
        .find(|body| body["status"] == status)
        .unwrap_or_else(|| panic!("a {status} post"))
}

#[tokio::test]
async fn every_image_is_returned_in_order_with_size_fields_or_its_failure() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    // item_2 has no file, so only item_1 and item_3 reach the describer: item_1 describes, item_3
    // replies with something that is not the description object.
    let describer = StubDescriber::new(vec![
        Ok(Ok(full_reply("first"))),
        Ok(Ok("I cannot describe this image.".to_owned())),
    ]);
    run_job(&stage, payload(&stage, None), &describer)
        .await
        .expect("the job completes even though two images failed");

    let calls = describer.calls.lock().unwrap().clone();
    assert_eq!(
        calls.len(),
        2,
        "an unreadable image never reaches the describer"
    );
    let (default_prompt, _) = DescribePrompt::for_instruction(DescribeModel::VisionCaptioner, None);
    assert_eq!(
        calls[0].0,
        default_prompt.system(),
        "omitted prompt = default"
    );
    assert_eq!(calls[0].1, default_prompt.user);
    assert_eq!(calls[0].2, (12, 8));
    assert_eq!(calls[1].2, (6, 10));

    let completed = terminal(&api, "completed");
    assert_eq!(completed["message"], "Described 1 of 3 image(s); 2 failed.");
    let result = &completed["result"];
    assert_eq!(result["model"], VISION_CAPTIONER_REPO);
    assert_eq!(result["datasetId"], "ds-1");
    assert_eq!(result["datasetVersion"], 3);
    assert_eq!(result["promptSource"], "default");
    assert_eq!(
        result["prompt"],
        default_describe_instruction(DescribeModel::VisionCaptioner)
    );
    assert_eq!(result["itemCount"], 3);
    assert_eq!(result["processedCount"], 3);
    assert_eq!(result["describedCount"], 1);
    assert_eq!(result["failedCount"], 2);
    assert_eq!(result["canceled"], false);
    assert!(
        result.get("items").is_none(),
        "the items are stored per item, never in the progress result"
    );
    let items = stored_items(&api);
    let ids: Vec<_> = items.iter().map(|item| item["itemId"].clone()).collect();
    assert_eq!(ids, vec![json!("item_1"), json!("item_2"), json!("item_3")]);

    let first = &items[0];
    assert_eq!(first["imagePath"], "images/item_1.png");
    assert_eq!(first["assetId"], "asset-1");
    assert_eq!(
        (first["width"].clone(), first["height"].clone()),
        (json!(12), json!(8))
    );
    for field in DESCRIBE_FIELDS {
        assert_eq!(first[field], format!("first {field}"));
    }
    assert_eq!(first["failed"], false);
    assert_eq!(first["error"], Value::Null);

    let unreadable = &items[1];
    assert_eq!(unreadable["failed"], true);
    assert!(unreadable["error"]
        .as_str()
        .unwrap()
        .starts_with("The image could not be read"));
    assert_eq!(unreadable["width"], Value::Null);
    assert_eq!(unreadable["assetId"], Value::Null);
    for field in DESCRIBE_FIELDS {
        assert_eq!(
            unreadable[field], "",
            "a failed item still carries every field"
        );
    }

    let unparsable = &items[2];
    assert_eq!(unparsable["failed"], true);
    assert!(unparsable["error"]
        .as_str()
        .unwrap()
        .contains("not a JSON object"));
    assert_eq!(
        (unparsable["width"].clone(), unparsable["height"].clone()),
        (json!(6), json!(10)),
        "the size is known even when the description failed"
    );

    // Per-image progress: a "describing" post before each image and a running result after it.
    let messages: Vec<_> = posts(&api)
        .iter()
        .filter(|body| body["status"] == "running")
        .map(|body| body["message"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        messages,
        vec![
            "Describing image 1 of 3.",
            "Described 1 of 3 images.",
            "Describing image 2 of 3.",
            "Described 2 of 3 images.",
            "Describing image 3 of 3.",
            "Described 3 of 3 images.",
        ]
    );
    let running_counts: Vec<_> = posts(&api)
        .iter()
        .filter(|body| body["status"] == "running" && body["result"].is_object())
        .map(|body| body["result"]["processedCount"].clone())
        .collect();
    assert_eq!(
        running_counts,
        vec![json!(1), json!(2), json!(3)],
        "counts stream in as images finish"
    );
    let appended: Vec<_> = api
        .appends
        .lock()
        .unwrap()
        .iter()
        .map(|body| body["items"][0]["position"].clone())
        .collect();
    assert_eq!(
        appended,
        vec![json!(0), json!(1), json!(2)],
        "one append per finished image"
    );
}

#[tokio::test]
async fn a_custom_prompt_and_a_generation_error_are_honoured_per_image() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let describer = StubDescriber::new(vec![Ok(Err(
        "Vision Captioner generation failed: boom".to_owned()
    ))]);
    // Re-describing ONE image is the same job with a one-item subset (the API filters the items).
    let mut subset = payload(&stage, Some("Describe only the clothing."));
    subset["items"] = json!([subset["items"][2].clone()]);
    run_job(&stage, subset, &describer)
        .await
        .expect("completes");
    let calls = describer.calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 1);
    assert!(calls[0]
        .0
        .starts_with("Describe only the clothing.\n\n## OUTPUT"));
    let result = terminal(&api, "completed")["result"].clone();
    assert_eq!(result["promptSource"], "custom");
    assert_eq!(result["prompt"], "Describe only the clothing.");
    let items = stored_items(&api);
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["itemId"], "item_3");
    assert_eq!(items[0]["failed"], true);
    assert_eq!(
        items[0]["error"],
        "Vision Captioner generation failed: boom"
    );
}

#[tokio::test]
async fn cancelling_mid_run_returns_the_images_already_described() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let mut describer = StubDescriber::new(vec![Ok(Ok(full_reply("first")))]);
    // The user cancels while the first image is being described.
    describer.cancel_after = Some((1, api.cancel.clone()));
    let error = run_job(&stage, payload(&stage, None), &describer)
        .await
        .expect_err("a canceled job ends canceled");
    assert!(matches!(error, WorkerError::Canceled(_)), "{error}");
    assert_eq!(describer.calls.lock().unwrap().len(), 1);
    assert!(
        posts(&api).iter().all(|body| body["status"] != "completed"),
        "a canceled job never reports completed"
    );
    let canceled = terminal(&api, "canceled");
    let result = &canceled["result"];
    assert_eq!(result["canceled"], true);
    assert_eq!(result["itemCount"], 3);
    assert_eq!(result["processedCount"], 1);
    let items = stored_items(&api);
    assert_eq!(
        items.len(),
        1,
        "the canceled job keeps the image it finished"
    );
    assert_eq!(items[0]["itemId"], "item_1");
    assert_eq!(items[0]["failed"], false);
    assert_eq!(items[0]["description"], "first description");
}

#[tokio::test]
async fn a_model_that_cannot_load_fails_the_job() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let describer = StubDescriber::new(vec![Err(WorkerError::Engine(
        "Vision Captioner load failed: missing weights".to_owned(),
    ))]);
    let error = run_job(&stage, payload(&stage, None), &describer)
        .await
        .expect_err("a load failure is not a per-image failure");
    assert!(error.to_string().contains("load failed"), "{error}");
    assert!(posts(&api).iter().all(|body| body["status"] != "completed"));
}

#[test]
fn the_request_refuses_other_models_unsafe_paths_and_oversized_prompts() {
    let stage = bare_stage();
    let base = payload(&stage, None);
    let refuse = |payload: Value, expect: &str| {
        let error = parse_batch_describe_request(
            &stage.settings,
            payload.as_object().expect("payload object"),
        )
        .err()
        .expect("refused");
        assert!(matches!(error, WorkerError::InvalidPayload(_)), "{error}");
        assert!(error.to_string().contains(expect), "{error}");
    };

    let mut other_model = base.clone();
    other_model["model"] = json!("someone/other-vlm");
    refuse(other_model, "does not support model");

    let mut unsupported_review = base.clone();
    unsupported_review["model"] = json!(JOYCAPTION_REPO);
    unsupported_review["reviewMode"] = json!("thorough");
    refuse(unsupported_review, "supports Fast mode only");

    // SW-7119: only the Qwen3.8 27B describer has tiers, and an unknown tier is refused.
    let mut unknown_tier = base.clone();
    unknown_tier["model"] = json!(QWEN38_27B_DESCRIBER_REPO);
    unknown_tier["variant"] = json!("q2");
    refuse(unknown_tier, "Unsupported describe tier");
    let mut tier_on_the_8b = base.clone();
    tier_on_the_8b["variant"] = json!("q4");
    refuse(tier_on_the_8b, "not available for this model");
    let mut numeric_tier = base.clone();
    numeric_tier["model"] = json!(QWEN38_27B_DESCRIBER_REPO);
    numeric_tier["variant"] = json!(8);
    refuse(numeric_tier, "must be a string");

    let mut outside = base.clone();
    outside["items"] = json!([{
        "itemId": "item_1",
        "imagePath": stage.dataset_root.join("../../escape.png").display().to_string(),
    }]);
    refuse(outside, "Batch describe item item_1 imagePath");

    let mut empty = base.clone();
    empty["items"] = json!([]);
    refuse(empty, "no images to describe");

    let mut long = base.clone();
    long["prompt"] =
        json!("x".repeat(sceneworks_core::dataset_batch_describe::MAX_DESCRIBE_PROMPT_CHARS + 1));
    refuse(long, "longer than");

    let mut not_text = base;
    not_text["prompt"] = json!(["a list"]);
    refuse(not_text, "must be a string");
}

// ── Parse retries (SW-7083) ───────────────────────────────────────────────────────────────────

/// The payload with only item_1 (12x8), for `model`.
#[test]
fn a_qwen38_request_carries_its_tier_into_the_result_and_shares_the_vision_prompt() {
    let stage = bare_stage();
    let parse = |tier: Option<&str>| {
        let mut payload = payload(&stage, None);
        payload["model"] = json!(QWEN38_27B_DESCRIBER_REPO);
        if let Some(tier) = tier {
            payload["variant"] = json!(tier);
        }
        parse_batch_describe_request(&stage.settings, payload.as_object().expect("object"))
            .expect("accepted")
    };
    let default_tier = parse(None);
    assert_eq!(
        default_tier.model,
        DescribeModel::Tiered(&QWEN38_27B_DESCRIBER)
    );
    assert_eq!(default_tier.tier, Some("q4"));
    assert_eq!(
        default_tier.prompt.instruction,
        default_describe_instruction(DescribeModel::VisionCaptioner),
        "the 27B describes with the Vision Captioner's full instruction"
    );
    let q8 = parse(Some("q8"));
    let result = batch_describe_result(&q8, &[], false);
    assert_eq!(result["model"], QWEN38_27B_DESCRIBER_REPO);
    assert_eq!(result["variant"], "q8");
}

/// SW-7204: the 27B's load names its installed block draft at the tier's precision (and the
/// Vision Captioner's names none), and the job result carries the describer's `decode` block and
/// the tier folder it loaded (SW-F394).
#[test]
fn the_qwen38_load_names_its_block_draft_and_the_result_carries_the_decode_record() {
    use crate::block_draft::BlockDraftChoice;
    let draft = BlockDraftChoice {
        repo: "SceneWorks/qwen3.8-27b-dflash2-domain".to_owned(),
        revision: "7e2ad844c0abefffd6f84340c7ed7bb654f4df3e".to_owned(),
        dir: PathBuf::from("/hub/dflash2"),
        precision: "q4",
        lm_head_precision: None,
        decided_for: "Mlx q4".to_owned(),
        auto_keeps_mtp: None,
        verify: gen_core::core_llm::SpeculativeVerify::Linear,
    };
    let (spec, _) = vision_describer_load(Path::new("/hub/q4-full"), Some(&draft));
    assert_eq!(spec.source, "/hub/q4-full");
    assert_eq!(spec.draft_source.as_deref(), Some("/hub/dflash2"));
    assert_eq!(spec.draft_quantize, Some(gen_core::core_llm::Quantize::Q4));
    // A draft `auto` keeps MTP over (Candle/CUDA) is left out of the load.
    let kept = BlockDraftChoice {
        decided_for: "CandleCuda q4".to_owned(),
        auto_keeps_mtp: Some("block draft: auto keeps MTP on CandleCuda q4".to_owned()),
        ..draft.clone()
    };
    let (left_out, _) = vision_describer_load(Path::new("/hub/q4-full"), Some(&kept));
    assert_eq!(left_out.draft_source, None);
    let (plain, _) = vision_describer_load(Path::new("/hub/q4-full"), None);
    assert_eq!(plain.draft_source, None);

    let stage = bare_stage();
    let mut payload = payload(&stage, None);
    payload["model"] = json!(QWEN38_27B_DESCRIBER_REPO);
    payload["variant"] = json!("q4");
    let request =
        parse_batch_describe_request(&stage.settings, payload.as_object().expect("object"))
            .expect("accepted");
    let qwen = VisionCaptionerDescriber::new(
        DescribeModel::Tiered(&QWEN38_27B_DESCRIBER),
        PathBuf::from("/hub/q4-full"),
        "decode-record".to_owned(),
    )
    .with_block_draft(Some(draft.clone()));
    qwen.decode.lock().unwrap().note(
        crate::block_draft::DecodePhase::Describe,
        None,
        None,
        Some(&draft),
    );
    let result = with_decode_record(batch_describe_result(&request, &[], false), &qwen);
    assert_eq!(result["decode"]["describe"]["generations"], 1);
    assert_eq!(result["decode"]["condense"]["generations"], 0);
    assert!(result["decode"]["describe"]["draftFallback"]
        .as_str()
        .is_some_and(|reason| reason.starts_with("block draft:")));
    // SW-F394: and names the tier folder it loaded.
    assert_eq!(result["executionIdentity"]["weightsDir"], "/hub/q4-full");

    let captioner = VisionCaptionerDescriber::new(
        DescribeModel::VisionCaptioner,
        PathBuf::from("/hub/vc"),
        "decode-record".to_owned(),
    );
    let result = with_decode_record(batch_describe_result(&request, &[], false), &captioner);
    assert!(!result.contains_key("decode"));
    assert!(!result.contains_key("executionIdentity"));
}

/// The pinned snapshot the CUDA smoke checks for each tier comes from the shipped catalog's rows:
/// the engine's re-host folder its row names for q4 and q8, the upstream repository's root for bf16.
/// The production resolver lands on exactly that folder when it is the cached snapshot.
#[test]
fn each_qwen38_tier_resolves_to_its_pinned_catalog_snapshot() {
    use sceneworks_core::dataset_batch_describe::{
        QWEN38_27B_DESCRIBER_CANDLE_REPO, QWEN38_27B_DESCRIBER_MLX_REPO,
        QWEN38_27B_DESCRIBER_MODEL_ID, QWEN38_27B_DESCRIBER_TIERS,
    };
    let entry = crate::test_env::shipped_catalog_entry(QWEN38_27B_DESCRIBER_MODEL_ID);
    let is_revision =
        |value: &str| value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit());
    for rehost in [
        QWEN38_27B_DESCRIBER_CANDLE_REPO,
        QWEN38_27B_DESCRIBER_MLX_REPO,
    ] {
        for tier in ["q4", "q8"] {
            let pinned = qwen38_pinned_snapshot(&entry, tier, rehost).expect("quantised row");
            assert_eq!(pinned.repo, rehost);
            assert!(is_revision(&pinned.revision), "{rehost} {tier}: {pinned:?}");
            assert_eq!(
                pinned.relative_dir,
                Path::new(&format!("models--{}", rehost.replace('/', "--")))
                    .join("snapshots")
                    .join(&pinned.revision)
                    .join(
                        QWEN38_27B_DESCRIBER
                            .tier_dir(rehost, tier)
                            .expect("a quantised row names its folder")
                    )
            );
        }
        // Full precision is the upstream repository on every lane, at its root.
        let bf16 = qwen38_pinned_snapshot(&entry, "bf16", rehost).expect("bf16 row");
        assert_eq!(bf16.repo, QWEN38_27B_DESCRIBER_REPO);
        assert!(is_revision(&bf16.revision), "{bf16:?}");
        assert_eq!(
            bf16.relative_dir,
            Path::new("models--huihui-ai--Huihui-Qwen3.8-27B-abliterated")
                .join("snapshots")
                .join(&bf16.revision)
        );
        assert_eq!(qwen38_pinned_snapshot(&entry, "q2", rehost), None);
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let hf_cache = tempfile::tempdir().expect("hf cache tempdir");
    let settings = test_settings(dir.path());
    let rehost = if cfg!(target_os = "macos") {
        QWEN38_27B_DESCRIBER_MLX_REPO
    } else {
        QWEN38_27B_DESCRIBER_CANDLE_REPO
    };
    let _env = crate::test_env::EnvVars::set(&[(
        "HF_HUB_CACHE",
        hf_cache.path().to_str().expect("utf-8"),
    )]);
    for tier in QWEN38_27B_DESCRIBER_TIERS {
        let pinned = qwen38_pinned_snapshot(&entry, tier, rehost).expect("pinned row");
        let snapshot = hf_cache
            .path()
            .join(format!("models--{}", pinned.repo.replace('/', "--")))
            .join("snapshots")
            .join(&pinned.revision);
        stage_tier_files(&snapshot, &pinned.repo, tier);
        let resolved = tiered_describer_weights_dir(&settings, &QWEN38_27B_DESCRIBER, tier)
            .expect("installed");
        assert!(
            resolved.ends_with(&pinned.relative_dir),
            "{tier} resolved to {}",
            resolved.display()
        );
    }
}

/// A quantised tier is the folder its catalog row names in this engine's re-host snapshot (never a
/// folder named after the tier), and full precision is
/// the upstream snapshot. A tier counts as installed only when every file its catalog row pins is
/// present: a partial download (some of them, as a cancelled download leaves) is refused by name.
#[test]
fn each_qwen38_tier_resolves_to_its_own_snapshot_folder() {
    use sceneworks_core::dataset_batch_describe::{
        QWEN38_27B_DESCRIBER_CANDLE_REPO, QWEN38_27B_DESCRIBER_MLX_REPO,
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let hf_cache = tempfile::tempdir().expect("hf cache tempdir");
    let settings = test_settings(dir.path());
    let rehost_repo = if cfg!(target_os = "macos") {
        QWEN38_27B_DESCRIBER_MLX_REPO
    } else {
        QWEN38_27B_DESCRIBER_CANDLE_REPO
    };
    let rehost = pinned_tier_snapshot(hf_cache.path(), rehost_repo, "q4");
    assert_eq!(
        rehost,
        pinned_tier_snapshot(hf_cache.path(), rehost_repo, "q8"),
        "q4 and q8 share the re-host's pinned revision"
    );
    let upstream = pinned_tier_snapshot(hf_cache.path(), QWEN38_27B_DESCRIBER_REPO, "bf16");
    stage_tier_files(&rehost, rehost_repo, "q4");
    // q8 holds only its config, as a download cancelled after its small files leaves it.
    let folder = |tier: &str| {
        QWEN38_27B_DESCRIBER
            .tier_dir(rehost_repo, tier)
            .expect("quantised row folder")
    };
    std::fs::create_dir_all(rehost.join(folder("q8"))).expect("q8 dir");
    std::fs::write(rehost.join(folder("q8")).join("config.json"), b"{}").expect("q8 config");
    stage_tier_files(&upstream, QWEN38_27B_DESCRIBER_REPO, "bf16");

    let _env = crate::test_env::EnvVars::set(&[(
        "HF_HUB_CACHE",
        hf_cache.path().to_str().expect("utf-8"),
    )]);
    let resolved =
        |tier: &str| tiered_describer_weights_dir(&settings, &QWEN38_27B_DESCRIBER, tier);
    let same = |left: &Path, right: &Path| {
        left.canonicalize().expect("left exists") == right.canonicalize().expect("right exists")
    };
    assert!(same(
        &resolved("q4").expect("q4 installed"),
        &rehost.join(folder("q4"))
    ));
    assert!(same(&resolved("bf16").expect("bf16 installed"), &upstream));
    let error = resolved("q8").expect_err("q8 has only some of its files");
    assert!(matches!(error, WorkerError::InvalidPayload(_)), "{error}");
    assert!(error.to_string().contains("q8 tier"), "{error}");

    // Full precision follows the same rule: a shard its index names is missing (a partial
    // download), so it is not installed, with the same plain message.
    std::fs::remove_file(upstream.join("model-fixture.safetensors")).expect("drop a shard");
    let error = resolved("bf16").expect_err("bf16 is missing a shard");
    assert!(matches!(error, WorkerError::InvalidPayload(_)), "{error}");
    assert!(
        error.to_string().ends_with(
            "The bf16 tier of the Qwen3.8 27B describer is not installed. Download that tier in \
             the Model Manager, or choose a tier that is installed."
        ),
        "{error}"
    );
}

/// A tier loads from the revision its catalog row pins. An older revision of the same re-host
/// holding MORE files (its plain `q4/` folder of a superseded pin, plus a `q4-full/` of its own)
/// never stands in for it: with the pinned revision installed the worker loads that one, and with
/// the pinned revision absent the tier is not installed, whatever else the cache holds.
#[test]
fn a_qwen38_tier_loads_its_pinned_revision_not_a_fuller_older_one() {
    use sceneworks_core::dataset_batch_describe::{
        QWEN38_27B_DESCRIBER_CANDLE_REPO, QWEN38_27B_DESCRIBER_MLX_REPO,
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let hf_cache = tempfile::tempdir().expect("hf cache tempdir");
    let settings = test_settings(dir.path());
    let repo = if cfg!(target_os = "macos") {
        QWEN38_27B_DESCRIBER_MLX_REPO
    } else {
        QWEN38_27B_DESCRIBER_CANDLE_REPO
    };
    let folder = QWEN38_27B_DESCRIBER
        .tier_dir(repo, "q4")
        .expect("q4 folder");
    let pinned = pinned_tier_snapshot(hf_cache.path(), repo, "q4");
    // The older revision: a complete plain `q4/` folder of twelve files and a complete copy of
    // the tier's own folder, more files than the pinned revision holds.
    let older = pinned.with_file_name("0123456789abcdef0123456789abcdef01234567");
    for index in 0..12 {
        let path = older.join("q4").join(format!("file-{index}.json"));
        std::fs::create_dir_all(path.parent().expect("parent")).expect("older q4 dir");
        std::fs::write(path, "{}").expect("older q4 file");
    }
    stage_tier_files(&older, repo, "q4");

    let _env = crate::test_env::EnvVars::set(&[(
        "HF_HUB_CACHE",
        hf_cache.path().to_str().expect("utf-8"),
    )]);
    // Only the older revision is cached: the pinned tier is not installed.
    let error = tiered_describer_weights_dir(&settings, &QWEN38_27B_DESCRIBER, "q4")
        .expect_err("an older revision is not the pinned tier");
    assert!(error.to_string().contains("q4 tier"), "{error}");

    stage_tier_files(&pinned, repo, "q4");
    let resolved = tiered_describer_weights_dir(&settings, &QWEN38_27B_DESCRIBER, "q4")
        .expect("the pinned q4");
    assert_eq!(
        resolved.canonicalize().expect("resolved exists"),
        pinned
            .join(&folder)
            .canonicalize()
            .expect("pinned folder exists"),
        "q4 resolves to snapshots/<pinned>/{folder}"
    );
}

/// The shipped 27B catalog entry, as the API attaches it to a describe job.
fn qwen38_job_payload(stage: &Stage, tier: &str) -> Value {
    tiered_job_payload(stage, &QWEN38_27B_DESCRIBER, tier)
}

/// A describe job on `describer`'s `tier`, carrying its shipped catalog entry as the API attaches it.
fn tiered_job_payload(stage: &Stage, describer: &TieredDescriber, tier: &str) -> Value {
    let mut job = payload(stage, None);
    job["model"] = json!(describer.repo);
    job["variant"] = json!(tier);
    job["modelManifestEntries"] =
        json!([crate::test_env::shipped_catalog_entry(describer.model_id)]);
    job
}

/// Each tier's memory floor is read from the lane block of the carried catalog entry, and a tier
/// above what the worker has is refused with both numbers; no floor or no budget refuses nothing.
#[test]
fn a_qwen38_tier_that_cannot_fit_is_refused_by_its_lane_floor() {
    let stage = stage("http://127.0.0.1:9".to_owned());
    for (lane, expect) in [("mlx", [27.0, 40.0, 66.0]), ("candle", [21.0, 33.0, 65.0])] {
        let floors = ["q4", "q8", "bf16"].map(|tier| {
            let job = qwen38_job_payload(&stage, tier);
            describer_tier_floor_gb(
                job.as_object().expect("payload"),
                &QWEN38_27B_DESCRIBER,
                lane,
                tier,
            )
            .unwrap_or_else(|| panic!("{lane} {tier} declares a floor"))
        });
        assert_eq!(floors, expect, "{lane}");
    }
    // A tier with no row falls back to the lane's conservative bf16 floor.
    let job = qwen38_job_payload(&stage, "q4");
    let job = job.as_object().expect("payload");
    assert_eq!(
        describer_tier_floor_gb(job, &QWEN38_27B_DESCRIBER, "mlx", "q2"),
        Some(66.0)
    );
    assert_eq!(
        describer_tier_floor_gb(&JsonObject::new(), &QWEN38_27B_DESCRIBER, "mlx", "q4"),
        None
    );

    let error = describer_fit_refusal(&QWEN38_27B_DESCRIBER, "q8", Some(38.0), Some(32.0))
        .expect_err("too big");
    assert!(matches!(error, WorkerError::AdmissionRefused(_)), "{error}");
    assert!(
        error.to_string().ends_with(
            "The q8 tier of the Qwen3.8 27B describer needs 38.0 GB of memory, but this worker \
             has 32.0 GB for it. Choose a smaller tier."
        ),
        "{error}"
    );
    describer_fit_refusal(&QWEN38_27B_DESCRIBER, "q4", Some(25.0), Some(32.0)).expect("fits");
    describer_fit_refusal(&QWEN38_27B_DESCRIBER, "q4", None, Some(8.0))
        .expect("no floor refuses nothing");
    describer_fit_refusal(&QWEN38_27B_DESCRIBER, "q4", Some(25.0), None)
        .expect("no budget refuses nothing");
    // Just under a whole-GiB floor reads as two different numbers, not "22 GB ... 22 GB".
    let error = describer_fit_refusal(&QWEN38_27B_DESCRIBER, "q4", Some(22.0), Some(21.7))
        .expect_err("too big");
    assert!(
        error.to_string().ends_with(
            "The q4 tier of the Qwen3.8 27B describer needs 22.0 GB of memory, but this worker \
             has 21.7 GB for it. It is the smallest tier, so choose another describer."
        ),
        "{error}"
    );
}

/// The Candle floors never admit a load the engine then refuses, nor one below its measured peak:
/// each is the smallest whole GiB at or above both candle-llm's CUDA load requirement (from the
/// shipped snapshots' safetensors headers, inference 99b92d73d) and the measured peak above
/// baseline (q4/q8: the full tiers, runs 44464665126 and 44464684497).
#[test]
fn each_candle_floor_covers_the_engine_load_requirement_and_the_measured_peak() {
    const MIB: f64 = 1024.0 * 1024.0;
    let stage = stage("http://127.0.0.1:9".to_owned());
    // (tier, engine load requirement in bytes, measured peak above baseline in MiB)
    for (tier, engine_bytes, peak_mib) in [
        ("q4", 17_875_551_126_u64, 21_061.0),
        ("q8", 30_251_474_194, 32_965.0),
        ("bf16", 69_520_866_634, 57_319.0),
    ] {
        let job = qwen38_job_payload(&stage, tier);
        let floor_gb = describer_tier_floor_gb(
            job.as_object().expect("payload"),
            &QWEN38_27B_DESCRIBER,
            "candle",
            tier,
        )
        .expect("floor");
        let need_mib = (engine_bytes as f64 / MIB).max(peak_mib);
        assert!(
            floor_gb * 1024.0 >= need_mib,
            "{tier}: {floor_gb} GiB < {need_mib} MiB"
        );
        assert!(
            (floor_gb - 1.0) * 1024.0 < need_mib,
            "{tier}: {floor_gb} GiB is not the smallest whole GiB covering {need_mib} MiB"
        );
    }
    // A 24 GB card (24,564 MiB total) admits q4 with up to 2,036 MiB in use (E3: every card the
    // plain tier's floor admitted), and with up to 3,060 MiB, never q8 or bf16.
    let card = 24_564.0 / 1024.0;
    for (tier, admitted) in [("q4", true), ("q8", false), ("bf16", false)] {
        let job = qwen38_job_payload(&stage, tier);
        let floor = describer_tier_floor_gb(
            job.as_object().expect("payload"),
            &QWEN38_27B_DESCRIBER,
            "candle",
            tier,
        );
        assert_eq!(
            describer_fit_refusal(
                &QWEN38_27B_DESCRIBER,
                tier,
                floor,
                Some(card - 2_036.0 / 1024.0)
            )
            .is_ok(),
            admitted,
            "{tier}"
        );
        assert_eq!(
            describer_fit_refusal(
                &QWEN38_27B_DESCRIBER,
                tier,
                floor,
                Some(card - 3_060.0 / 1024.0)
            )
            .is_ok(),
            admitted,
            "{tier}"
        );
    }
}

/// A second describe job for the tier the first job left in the refine cache is admitted: the
/// cached model is reused, so the free VRAM it occupies is not held against it. Asking the cache
/// evicts nothing: a different cached refiner stays resident (its weights are credited instead).
/// No GPU or model: the cache holds unit models and the free-VRAM readings are the numbers a
/// 32 GiB card would report.
#[test]
fn a_second_qwen38_job_is_not_refused_for_the_model_the_first_job_left_cached() {
    use crate::cache_thread::{CacheAccess, CacheThread};
    let stage = stage("http://127.0.0.1:9".to_owned());
    let job = qwen38_job_payload(&stage, "q4");
    let floor = describer_tier_floor_gb(
        job.as_object().expect("payload"),
        &QWEN38_27B_DESCRIBER,
        "candle",
        "q4",
    );
    assert_eq!(floor, Some(21.0));
    // A 32 GiB card holding the first job's q4 model (measured 21,061 MiB, 20.57 GiB) has about
    // 11 GiB free.
    let free_with_q4_cached = Some(32.0 - 20.57);
    let free_after_drop = Some(32.0);

    // The refused case the old check produced: the full floor against the free VRAM alone.
    assert!(
        describer_fit_refusal(&QWEN38_27B_DESCRIBER, "q4", floor, free_with_q4_cached).is_err()
    );

    // The same tier still cached: reused, admitted, and still resident afterwards.
    let mut cache = CacheThread::<&str, ()>::new(true);
    cache.install("q4", ());
    let (access, other) = cache.access_for(&"q4");
    assert_eq!((access, other), (CacheAccess::Warm, None));
    assert_eq!(cache.resident_key(), Some(&"q4"));
    describer_cached_fit_refusal(access, &QWEN38_27B_DESCRIBER, "q4", floor, None)
        .expect("a cached tier is admitted");

    // A different refiner cached: reported, not dropped; its credited memory counts.
    cache.install("q8", ());
    let (access, other) = cache.access_for(&"q4");
    assert_eq!((access, other), (CacheAccess::Cold, Some(&"q8")));
    assert_eq!(cache.resident_key(), Some(&"q8"), "asking evicts nothing");
    describer_cached_fit_refusal(access, &QWEN38_27B_DESCRIBER, "q4", floor, free_after_drop)
        .expect("the credited memory counts");

    // A cold load that truly cannot fit is still refused.
    let error = describer_cached_fit_refusal(
        CacheAccess::Cold,
        &QWEN38_27B_DESCRIBER,
        "q4",
        floor,
        Some(20.0),
    )
    .expect_err("too big");
    assert!(error.to_string().contains("needs 21.0 GB"), "{error}");

    // A 24 GB card (24,564 MiB total) is admitted cold with 21,504 MiB free and refused below.
    describer_cached_fit_refusal(
        CacheAccess::Cold,
        &QWEN38_27B_DESCRIBER,
        "q4",
        floor,
        Some(24_564.0 / 1024.0),
    )
    .expect("an idle 24 GB card admits q4");
    describer_cached_fit_refusal(
        CacheAccess::Cold,
        &QWEN38_27B_DESCRIBER,
        "q4",
        floor,
        Some(21_504.0 / 1024.0),
    )
    .expect("21,504 MiB free admits q4");
    assert!(describer_cached_fit_refusal(
        CacheAccess::Cold,
        &QWEN38_27B_DESCRIBER,
        "q4",
        floor,
        Some(21_503.0 / 1024.0)
    )
    .is_err());
}

/// A cold Candle load evicts the cached image/video generator BEFORE free VRAM is read, so a describe
/// started within the generator cache's idle window sees the memory that generator held. A warm tier
/// needs no reading and evicts nothing. No GPU: the generator is a unit model in a cache, and the
/// probe reports what a 32 GiB card holding a 21.48 GiB generator would report.
#[tokio::test]
async fn a_cold_refiner_load_evicts_the_generator_and_a_warm_load_skips_the_probe() {
    use crate::cache_thread::{CacheAccess, CacheThread};
    let stage = stage("http://127.0.0.1:9".to_owned());
    let job = qwen38_job_payload(&stage, "q4");
    let floor = describer_tier_floor_gb(
        job.as_object().expect("payload"),
        &QWEN38_27B_DESCRIBER,
        "candle",
        "q4",
    );
    let generators = Mutex::new(CacheThread::<&str, ()>::new(false));
    let steps = Mutex::new(Vec::<&str>::new());
    let (generators, steps) = (&generators, &steps);
    let evict = || async move {
        steps.lock().unwrap().push("evict");
        Ok(generators.lock().unwrap().evict().is_some())
    };
    let probe = || async move {
        steps.lock().unwrap().push("probe");
        let generator_resident = !generators.lock().unwrap().is_empty();
        Ok(Some(crate::fit_gate::VramBudget {
            free_gb: if generator_resident {
                32.0 - 21.48
            } else {
                32.0
            },
            total_gb: 32.0,
        }))
    };

    // A generator left cached by an image job: dropped first, so the reading sees its memory free.
    generators.lock().unwrap().install("txt2img", ());
    let free = crate::refine_model_cache::refiner_cold_load_free_gb(
        CacheAccess::Cold,
        None,
        0.0,
        evict,
        probe,
    )
    .await
    .expect("evict and probe succeed");
    assert_eq!(*steps.lock().unwrap(), ["evict", "probe"]);
    assert_eq!(free, Some(32.0));
    describer_cached_fit_refusal(CacheAccess::Cold, &QWEN38_27B_DESCRIBER, "q4", floor, free)
        .expect("the generator's memory counts once it is evicted");
    // The order matters: reading before the eviction would refuse a load that fits.
    assert!(describer_fit_refusal(&QWEN38_27B_DESCRIBER, "q4", floor, Some(32.0 - 21.48)).is_err());

    // A warm tier reuses the resident describer: no eviction, no reading, admitted.
    steps.lock().unwrap().clear();
    generators.lock().unwrap().install("txt2img", ());
    let free = crate::refine_model_cache::refiner_cold_load_free_gb(
        CacheAccess::Warm,
        None,
        0.0,
        evict,
        probe,
    )
    .await
    .expect("warm needs nothing");
    assert_eq!(free, None);
    assert!(steps.lock().unwrap().is_empty());
    assert!(
        !generators.lock().unwrap().is_empty(),
        "a warm describe keeps the generator"
    );

    // A failed eviction fails the admission rather than reading a stale card.
    let error = crate::refine_model_cache::refiner_cold_load_free_gb(
        CacheAccess::Cold,
        None,
        0.0,
        || async {
            Err::<bool, _>(WorkerError::Engine(
                "generator cache worker stopped".to_owned(),
            ))
        },
        probe,
    )
    .await
    .expect_err("eviction error propagates");
    assert!(error.to_string().contains("stopped"), "{error}");
    assert!(
        steps.lock().unwrap().is_empty(),
        "no probe after a failed eviction"
    );
}

/// Qwen4 q4 beside a cached 12 GB image model whose size nobody recorded. A card that could never hold
/// the tier refuses it and keeps the image model; any other card unloads that model and decides on
/// what is free then. No GPU: the generator is a unit model in a cache, and the probe reports what
/// the card would.
#[tokio::test]
async fn a_qwen4_job_unloads_the_cached_generator_only_on_a_card_that_could_hold_it() {
    use crate::cache_thread::{CacheAccess, CacheThread};
    let qwen4 = &QWEN4_35B_A3B_DESCRIBER;
    assert!(qwen4.refused_before_unloading && !QWEN38_27B_DESCRIBER.refused_before_unloading);
    let floor = Some(26.0);
    let generators = Mutex::new(CacheThread::<&str, ()>::new(false));
    let generators = &generators;
    for (card_gb, other_programs_gb, refused_with_gb, still_loaded) in [
        (32.0, 1.0, None, false),
        (16.0, 1.0, Some("16.0"), true),
        (32.0, 10.0, Some("22.0"), false),
    ] {
        generators.lock().unwrap().install("txt2img", ());
        let free = crate::refine_model_cache::refiner_cold_load_free_gb(
            CacheAccess::Cold,
            floor,
            0.0,
            || async move { Ok(generators.lock().unwrap().evict().is_some()) },
            || async move {
                let loaded = !generators.lock().unwrap().is_empty();
                Ok(Some(crate::fit_gate::VramBudget {
                    free_gb: card_gb - other_programs_gb - if loaded { 12.0 } else { 0.0 },
                    total_gb: card_gb,
                }))
            },
        )
        .await
        .expect("probe");
        let refusal = describer_cached_fit_refusal(CacheAccess::Cold, qwen4, "q4", floor, free)
            .err()
            .map(|error| error.to_string());
        let case = format!("{card_gb} GB card, {other_programs_gb} GB held by other programs");
        assert_eq!(refusal.is_some(), refused_with_gb.is_some(), "{case}");
        if let (Some(refusal), Some(available_gb)) = (refusal, refused_with_gb) {
            assert!(
                refusal.ends_with(&format!(
                    "The q4 tier of the Qwen4 35B-A3B describer needs 26.0 GB of memory, but this \
                     worker has {available_gb} GB for it. It is the smallest tier, so choose \
                     another describer."
                )),
                "{case}: {refusal}"
            );
        }
        assert_eq!(
            !generators.lock().unwrap().is_empty(),
            still_loaded,
            "{case}"
        );
    }
}

/// A refused job evicts nothing beyond the generator: with the 8B Vision Captioner resident, a
/// bf16 27B job on a 24 GB card (8B weights credited, capped at the card's total) is refused and
/// the 8B stays in the refine cache. The same job on a 96 GB card is admitted on the credit, and
/// its own load (not the check) drops the 8B. No GPU or model: unit models and card readings.
#[tokio::test]
async fn a_refused_qwen38_job_leaves_the_cached_refiner_resident() {
    use crate::cache_thread::{CacheAccess, CacheThread};
    let stage = stage("http://127.0.0.1:9".to_owned());
    let job = qwen38_job_payload(&stage, "bf16");
    let floor = describer_tier_floor_gb(
        job.as_object().expect("payload"),
        &QWEN38_27B_DESCRIBER,
        "candle",
        "bf16",
    );
    let mut refiners = CacheThread::<&str, ()>::new(true);
    refiners.install("vision-captioner-8b", ());
    let (access, other) = refiners.access_for(&"qwen38-bf16");
    assert_eq!(
        (access, other),
        (CacheAccess::Cold, Some(&"vision-captioner-8b"))
    );
    // The 8B's bf16 weights, as `cached_refiner_weights_gb` reads them from its safetensors.
    let eight_b_gb = 16.3;
    for (card_gb, admitted) in [(24_564.0 / 1024.0, false), (97_887.0 / 1024.0, true)] {
        let free = crate::refine_model_cache::refiner_cold_load_free_gb(
            access,
            None,
            eight_b_gb,
            || async { Ok(false) },
            || async move {
                Ok(Some(crate::fit_gate::VramBudget {
                    free_gb: card_gb - eight_b_gb - 1.0,
                    total_gb: card_gb,
                }))
            },
        )
        .await
        .expect("probe");
        assert!(
            free.expect("reading") <= card_gb,
            "the credit is capped at the card"
        );
        assert_eq!(
            describer_cached_fit_refusal(access, &QWEN38_27B_DESCRIBER, "bf16", floor, free)
                .is_ok(),
            admitted,
            "{card_gb} GiB card"
        );
        assert_eq!(
            refiners.resident_key(),
            Some(&"vision-captioner-8b"),
            "the check evicts no refiner"
        );
    }
}

/// A describer's load and generation failures name the model in use: the 27B's say "Qwen3.8 27B
/// describer", the 8B's keep "Vision Captioner". The load failure is driven for real through the
/// refine cache against a folder that holds no model (nothing loads, nothing downloads).
#[tokio::test]
async fn a_describer_failure_names_the_model_in_use() {
    assert_eq!(
        DescribeModel::VisionCaptioner.display_name(),
        "Vision Captioner"
    );
    assert_eq!(
        DescribeModel::Tiered(&QWEN38_27B_DESCRIBER).display_name(),
        "Qwen3.8 27B describer"
    );
    let empty = tempfile::tempdir().expect("empty weights dir");
    let _env = crate::test_env::EnvVars::set(&[("HF_HUB_OFFLINE", "1")]);
    let (prompt, _) =
        DescribePrompt::for_instruction(DescribeModel::Tiered(&QWEN38_27B_DESCRIBER), None);
    for (model, expected) in [
        (
            DescribeModel::Tiered(&QWEN38_27B_DESCRIBER),
            "Qwen3.8 27B describer load failed",
        ),
        (
            DescribeModel::VisionCaptioner,
            "Vision Captioner load failed",
        ),
    ] {
        let describer = VisionCaptionerDescriber::new(
            model,
            empty.path().join("no-model"),
            "label-test".to_owned(),
        );
        let error = describer
            .describe(
                image::DynamicImage::new_rgb8(8, 8),
                &prompt,
                CancelFlag::new(),
            )
            .await
            .expect_err("nothing to load");
        assert!(matches!(error, WorkerError::Engine(_)), "{error}");
        assert!(error.to_string().contains(expected), "{error}");
    }
}

/// A condense-only 27B job loads the tier its rows were described with, so it parses that tier
/// from `variant` and is refused by name, before anything is condensed, when the tier is not
/// installed. A measure-only job of the same tier loads nothing and is not refused for it.
#[tokio::test]
async fn a_qwen38_condense_only_job_uses_its_tier_and_refuses_one_not_installed() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let condense_payload = |mode: &str| {
        let mut payload = qwen38_job_payload(&stage, "q8");
        let entry = fit_entry(1024);
        payload["fitTo"] = entry["id"].clone();
        payload["fitToManifestEntry"] = entry;
        payload[mode] = json!(true);
        payload["items"] = json!([{
            "itemId": "item_1",
            "imagePath": stage.dataset_root.join("images/item_1.png").display().to_string(),
            "relativePath": "images/item_1.png",
            "assetId": null,
            "width": 640,
            "height": 480,
            "fields": { "description": "A woman, woman_1." },
            "condensedText": "woman_1.",
        }]);
        payload
    };
    let request = parse_batch_describe_request(
        &stage.settings,
        condense_payload("condenseOnly").as_object().unwrap(),
    )
    .expect("parses");
    assert_eq!(request.model, DescribeModel::Tiered(&QWEN38_27B_DESCRIBER));
    assert_eq!(request.tier, Some("q8"));

    let run = |payload: Value| {
        let api_client = ApiClient::new(&stage.settings);
        let mut job: JobSnapshot =
            serde_json::from_value(job_value("describe-job", false)).expect("job");
        job.payload = payload.as_object().expect("payload object").clone();
        let settings = stage.settings.clone();
        async move { run_dataset_batch_describe_job(&api_client, &settings, &job).await }
    };
    let error = run(condense_payload("condenseOnly"))
        .await
        .expect_err("an uninstalled tier is refused");
    assert!(
        error.to_string().ends_with(
            "The q8 tier of the Qwen3.8 27B describer is not installed. Download that tier in \
             the Model Manager, or choose a tier that is installed."
        ),
        "{error}"
    );
    assert!(stored_items(&api).is_empty(), "nothing was condensed");

    let measured = run(condense_payload("measureOnly")).await;
    assert!(
        measured
            .as_ref()
            .err()
            .is_none_or(|error| !error.to_string().contains("not installed")),
        "{measured:?}"
    );
}

/// The tiered describer whose catalog entry serves `tier` from `repo`.
#[cfg(test)]
fn describer_served_from(repo: &str, tier: &str) -> &'static TieredDescriber {
    sceneworks_core::dataset_batch_describe::TIERED_DESCRIBERS
        .iter()
        .find(|describer| !describer.tier_files(repo, tier).is_empty())
        .unwrap_or_else(|| panic!("{repo} {tier} has a catalog row"))
}

/// Stage every file the catalog row of `repo`'s `tier` pins in `snapshot`, as a finished tier
/// download leaves it: a shard glob becomes one shard, named by the index in its own folder (the
/// snapshot root for bf16, the tier folder for a sharded Candle tier). Marked `cfg(test)` so the
/// model-artifact inventory scan reads it as a test-only item.
#[cfg(test)]
fn stage_tier_files(snapshot: &Path, repo: &str, tier: &str) {
    for file in describer_served_from(repo, tier).tier_files(repo, tier) {
        let file = file.replace('*', "fixture");
        let path = snapshot.join(&file);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("snapshot dir");
        let body = if file.ends_with("model.safetensors.index.json") {
            json!({ "weight_map": { "w": "model-fixture.safetensors" } }).to_string()
        } else {
            "{}".to_owned()
        };
        std::fs::write(path, body).expect("tier file");
    }
}

/// The snapshot of `repo` in `hf_cache` at the revision the catalog row of `tier` pins: the one
/// the worker loads that tier from. Marked `cfg(test)` like the above.
#[cfg(test)]
fn pinned_tier_snapshot(hf_cache: &Path, repo: &str, tier: &str) -> std::path::PathBuf {
    let revision = describer_served_from(repo, tier)
        .tier_revision(repo, tier)
        .unwrap_or_else(|| panic!("{repo} {tier} pins a revision"));
    hf_cache
        .join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots")
        .join(revision)
}

/// Stage `tier` fully in its pinned re-host snapshot of `hf_cache`. Marked `cfg(test)` like the
/// above.
#[cfg(test)]
fn stage_installed_tier(hf_cache: &Path, repo: &str, tier: &str) {
    stage_tier_files(&pinned_tier_snapshot(hf_cache, repo, tier), repo, tier);
}

/// AC3: a tier that is not installed, or that cannot fit, ends the job before any image is
/// described: no progress post, no stored item, and the job's error says what to do.
#[tokio::test]
async fn a_qwen38_job_refuses_an_uninstalled_or_oversized_tier_before_any_image() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let hf_cache = &stage.hub;
    let run = |payload: Value| {
        let api_client = ApiClient::new(&stage.settings);
        let mut job: JobSnapshot =
            serde_json::from_value(job_value("describe-job", false)).expect("job");
        job.payload = payload.as_object().expect("payload object").clone();
        let settings = stage.settings.clone();
        async move { run_dataset_batch_describe_job(&api_client, &settings, &job).await }
    };

    // Nothing installed: refused by name, before the first image.
    let error = run(qwen38_job_payload(&stage, "q8"))
        .await
        .expect_err("an uninstalled tier is refused");
    assert!(
        error.to_string().ends_with(
            "The q8 tier of the Qwen3.8 27B describer is not installed. Download that tier in \
             the Model Manager, or choose a tier that is installed."
        ),
        "{error}"
    );

    // A partial q8 (its config and tokenizer present, its weights missing, as a cancelled
    // download leaves it): refused with the same plain message, before the first image.
    {
        use sceneworks_core::dataset_batch_describe::{
            QWEN38_27B_DESCRIBER_CANDLE_REPO, QWEN38_27B_DESCRIBER_MLX_REPO,
        };
        let repo = if cfg!(target_os = "macos") {
            QWEN38_27B_DESCRIBER_MLX_REPO
        } else {
            QWEN38_27B_DESCRIBER_CANDLE_REPO
        };
        stage_installed_tier(hf_cache.path(), repo, "q8");
        // The MLX folder's one weights file, or one of the Candle folder's indexed shards (its
        // index stays, naming the shard that is gone).
        let weights = if cfg!(target_os = "macos") {
            "model.safetensors"
        } else {
            "model-fixture.safetensors"
        };
        let weights = pinned_tier_snapshot(hf_cache.path(), repo, "q8")
            .join(
                QWEN38_27B_DESCRIBER
                    .tier_dir(repo, "q8")
                    .expect("q8 folder"),
            )
            .join(weights);
        std::fs::remove_file(weights).expect("drop the q8 weights");
    }
    let error = run(qwen38_job_payload(&stage, "q8"))
        .await
        .expect_err("a partial tier is refused");
    assert!(
        error
            .to_string()
            .ends_with("The q8 tier of the Qwen3.8 27B describer is not installed. Download that tier in the Model Manager, or choose a tier that is installed."),
        "{error}"
    );

    // The installed q4 tier on a Mac emulated at 16 GB: refused for memory, before the first image.
    #[cfg(target_os = "macos")]
    {
        stage_installed_tier(
            hf_cache.path(),
            sceneworks_core::dataset_batch_describe::QWEN38_27B_DESCRIBER_MLX_REPO,
            "q4",
        );
        let error = {
            let _env =
                crate::test_env::EnvVars::set(&[(crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "16")]);
            run(qwen38_job_payload(&stage, "q4")).await
        }
        .expect_err("a tier above the machine is refused");
        assert!(
            error.to_string().ends_with(
                "The q4 tier of the Qwen3.8 27B describer needs 27.0 GB of memory, but this \
                 worker has 16.0 GB for it. It is the smallest tier, so choose another \
                 describer."
            ),
            "{error}"
        );
    }

    assert!(posts(&api).is_empty(), "no progress was posted");
    assert!(stored_items(&api).is_empty(), "no image was described");
}

/// Qwen4 runs through the same steps as Qwen3.8-27B: a tier that is not installed, is installed in
/// part (one lookup-table file missing) or cannot fit ends the job before any image, by name.
#[tokio::test]
async fn a_qwen4_job_refuses_an_uninstalled_or_oversized_tier_before_any_image() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let qwen4 = &QWEN4_35B_A3B_DESCRIBER;
    let run = |tier: &'static str| {
        let api_client = ApiClient::new(&stage.settings);
        let mut job: JobSnapshot =
            serde_json::from_value(job_value("describe-job", false)).expect("job");
        job.payload = tiered_job_payload(&stage, qwen4, tier)
            .as_object()
            .expect("payload object")
            .clone();
        let settings = stage.settings.clone();
        async move { run_dataset_batch_describe_job(&api_client, &settings, &job).await }
    };
    for tier in qwen4.tiers.iter().copied() {
        let not_installed = format!(
            "The {tier} tier of the Qwen4 35B-A3B describer is not installed. Download that tier \
             in the Model Manager, or choose a tier that is installed."
        );
        let error = run(tier).await.expect_err("nothing is installed");
        assert!(error.to_string().ends_with(&not_installed), "{error}");

        let repo = qwen4.tier_repo(std::env::consts::OS, tier).expect("a repo");
        stage_installed_tier(stage.hub.path(), repo, tier);
        let folder = pinned_tier_snapshot(stage.hub.path(), repo, tier)
            .join(qwen4.tier_dir(repo, tier).expect("a folder"));
        assert_eq!(
            tiered_describer_weights_dir(&stage.settings, qwen4, tier)
                .expect("installed")
                .canonicalize()
                .unwrap(),
            folder.canonicalize().unwrap()
        );
        // The shard index also names a lookup-table file, and that one is not there.
        std::fs::write(
            folder.join("model.safetensors.index.json"),
            json!({ "weight_map": {
                "w": "model-fixture.safetensors", "table": "ngram-table-missing.safetensors"
            }})
            .to_string(),
        )
        .unwrap();
        let error = run(tier).await.expect_err("a part is missing");
        assert!(error.to_string().ends_with(&not_installed), "{error}");
        stage_installed_tier(stage.hub.path(), repo, tier);

        #[cfg(target_os = "macos")]
        {
            let error = {
                let _env = crate::test_env::EnvVars::set(&[(
                    crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV,
                    "16",
                )]);
                run(tier).await
            }
            .expect_err("a tier above the machine is refused");
            let error = error.to_string();
            assert!(
                error.contains(&format!(
                    "The {tier} tier of the Qwen4 35B-A3B describer needs "
                )) && error.ends_with(if tier == "q4" {
                    "16.0 GB for it. It is the smallest tier, so choose another describer."
                } else {
                    "16.0 GB for it. Choose a smaller tier."
                }),
                "{error}"
            );
        }
    }
    assert!(posts(&api).is_empty(), "no progress was posted");
    assert!(stored_items(&api).is_empty(), "no image was described");
}

fn one_image_payload(stage: &Stage, model: &str) -> Value {
    let mut one = payload(stage, None);
    one["model"] = json!(model);
    one["items"] = json!([one["items"][0].clone()]);
    one
}

#[tokio::test]
async fn a_malformed_reply_is_described_again_until_it_parses() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let describer = StubDescriber::joycaption_like(vec![
        Ok(Ok("A woman, woman_1, stands by a window.".to_owned())),
        Ok(Ok(format!("Here you go: {}", full_reply("retry")))),
    ]);
    run_job(
        &stage,
        one_image_payload(&stage, JOYCAPTION_REPO),
        &describer,
    )
    .await
    .expect("completes");
    assert_eq!(describer.calls.lock().unwrap().len(), 2, "one retry");
    let completed = terminal(&api, "completed");
    assert_eq!(completed["message"], "Described 1 image(s).");
    let item = &stored_items(&api)[0];
    assert_eq!(item["failed"], false);
    assert_eq!(item["description"], "retry description");
    assert_eq!(completed["result"]["model"], JOYCAPTION_REPO);
    assert!(
        posts(&api)
            .iter()
            .any(|body| body["message"].as_str().is_some_and(
                |message| message.starts_with("Describing image 1 of 1 again (attempt 2)")
            )),
        "the retry is visible in progress"
    );
}

#[tokio::test]
async fn an_image_whose_replies_never_parse_is_flagged_after_the_last_retry() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let describer = StubDescriber::joycaption_like(vec![
        Ok(Ok("no json".to_owned())),
        Ok(Ok("{}".to_owned())),
        Ok(Ok("still no json".to_owned())),
    ]);
    run_job(
        &stage,
        one_image_payload(&stage, JOYCAPTION_REPO),
        &describer,
    )
    .await
    .expect("a flagged image does not fail the job");
    assert_eq!(
        describer.calls.lock().unwrap().len(),
        1 + JOYCAPTION_PARSE_RETRIES,
        "bounded retries"
    );
    let completed = terminal(&api, "completed");
    let result = &completed["result"];
    assert_eq!(result["failedCount"], 1);
    let items = stored_items(&api);
    assert_eq!(items.len(), 1, "the failed image is returned, not dropped");
    assert_eq!(items[0]["itemId"], "item_1");
    assert_eq!(items[0]["failed"], true);
    assert_eq!(
        (items[0]["width"].clone(), items[0]["height"].clone()),
        (json!(12), json!(8))
    );
    let error = items[0]["error"].as_str().unwrap();
    assert!(error.contains("no complete JSON object"), "{error}");
    assert!(error.contains("(after 3 attempts)"), "{error}");
}

#[tokio::test]
async fn a_generation_error_is_flagged_without_a_retry() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let describer = StubDescriber::joycaption_like(vec![Ok(Err(
        "JoyCaption MLX generation failed: boom".to_owned(),
    ))]);
    run_job(
        &stage,
        one_image_payload(&stage, JOYCAPTION_REPO),
        &describer,
    )
    .await
    .expect("completes");
    assert_eq!(describer.calls.lock().unwrap().len(), 1);
    assert_eq!(terminal(&api, "completed")["result"]["failedCount"], 1);
    let item = &stored_items(&api)[0];
    assert_eq!(item["failed"], true);
    assert_eq!(item["error"], "JoyCaption MLX generation failed: boom");
}

#[tokio::test]
async fn a_cut_off_vision_reply_is_stored_described_with_its_notice() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let full = contract_order_reply(&["woman_1", "man_1", "girl_1"]);
    let raw = cut_at_entry(&full, "girl_1", 40);
    let describer = StubDescriber::new(vec![Ok(Ok(raw))]);
    run_job(
        &stage,
        one_image_payload(&stage, VISION_CAPTIONER_REPO),
        &describer,
    )
    .await
    .expect("completes");
    assert_eq!(describer.calls.lock().unwrap().len(), 1, "not retried");
    assert_eq!(terminal(&api, "completed")["result"]["failedCount"], 0);
    let items = stored_items(&api);
    assert_eq!(items[0]["failed"], false);
    assert_eq!(items[0]["error"], Value::Null);
    assert_eq!(items[0]["description"], "full description");
    assert_eq!(
        items[0]["pose"],
        format!("{}\n{}", pose_line_for("woman_1"), pose_line_for("man_1"))
    );
    assert!(items[0]["notice"]
        .as_str()
        .unwrap()
        .contains("the pose covers only the first 2 people"));
}

#[tokio::test]
async fn a_cut_off_joycaption_reply_is_retried_then_recovered() {
    let (url, api) = spawn_stub_api().await;
    let staged = stage(url);
    let cut = "{\"description\": \"a man, man_1, in a coat\", \"style\": \"photo\", \
               \"camera\": \"\", \"composition\": \"wide\", \"lighting\": \"dusk\", \
               \"environment\": \"a street\", \"pose\": \"man_1 stands upright, chest";
    let describer = StubDescriber::joycaption_like(vec![
        Ok(Ok(cut.to_owned())),
        Ok(Ok(cut.to_owned())),
        Ok(Ok(cut.to_owned())),
    ]);
    run_job(
        &staged,
        one_image_payload(&staged, JOYCAPTION_REPO),
        &describer,
    )
    .await
    .expect("completes");
    assert_eq!(
        describer.calls.lock().unwrap().len(),
        1 + JOYCAPTION_PARSE_RETRIES,
        "the retries are spent before anything is recovered"
    );
    let items = stored_items(&api);
    assert_eq!(items[0]["failed"], false);
    assert_eq!(items[0]["lighting"], "dusk");
    assert_eq!(items[0]["pose"], "", "a cut plain-text pose is never kept");
    assert_eq!(
        items[0]["notice"],
        "The reply reached the length limit: the pose was cut off before any person was \
         complete, so it is left out; the other fields are complete."
    );

    // A retry that completes wins over recovery.
    let (url, api) = spawn_stub_api().await;
    let staged = stage(url);
    let describer =
        StubDescriber::joycaption_like(vec![Ok(Ok(cut.to_owned())), Ok(Ok(full_reply("whole")))]);
    run_job(
        &staged,
        one_image_payload(&staged, JOYCAPTION_REPO),
        &describer,
    )
    .await
    .expect("completes");
    let items = stored_items(&api);
    assert_eq!(items[0]["pose"], "whole pose");
    assert_eq!(items[0]["notice"], Value::Null);

    // Cut before the description: still a failure, with the plain length message after retries.
    let (url, api) = spawn_stub_api().await;
    let staged = stage(url);
    let early = "{\"description\": \"a man, man_1, in a";
    let describer = StubDescriber::joycaption_like(vec![
        Ok(Ok(early.to_owned())),
        Ok(Ok(early.to_owned())),
        Ok(Ok(early.to_owned())),
    ]);
    run_job(
        &staged,
        one_image_payload(&staged, JOYCAPTION_REPO),
        &describer,
    )
    .await
    .expect("completes");
    let items = stored_items(&api);
    assert_eq!(items[0]["failed"], true);
    assert_eq!(items[0]["error"], CUT_OFF_BEFORE_DESCRIPTION);
}

#[tokio::test]
async fn the_vision_captioner_is_not_retried() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let describer = StubDescriber::new(vec![Ok(Ok("no json".to_owned()))]);
    run_job(
        &stage,
        one_image_payload(&stage, VISION_CAPTIONER_REPO),
        &describer,
    )
    .await
    .expect("completes");
    assert_eq!(describer.calls.lock().unwrap().len(), 1);
    assert_eq!(terminal(&api, "completed")["result"]["failedCount"], 1);
}

#[tokio::test]
async fn a_cancel_before_a_retry_ends_the_job_without_another_attempt() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let mut describer = StubDescriber::joycaption_like(vec![Ok(Ok("no json".to_owned()))]);
    // The user cancels while the first attempt runs; its reply is malformed.
    describer.cancel_after = Some((1, api.cancel.clone()));
    let error = run_job(
        &stage,
        one_image_payload(&stage, JOYCAPTION_REPO),
        &describer,
    )
    .await
    .expect_err("canceled");
    assert!(matches!(error, WorkerError::Canceled(_)), "{error}");
    assert_eq!(
        describer.calls.lock().unwrap().len(),
        1,
        "no retry after cancel"
    );
    let canceled = terminal(&api, "canceled");
    assert_eq!(canceled["result"]["processedCount"], 0);
}

// ── The JoyCaption describer over a stub captioner ────────────────────────────────────────────

use gen_core::{
    CaptionCapabilities, CaptionOutput, CaptionRequest, Captioner, CaptionerDescriptor,
};

/// What the stub captioner saw on one call.
#[derive(Clone, Debug)]
struct CaptionCall {
    prompt: String,
    custom_prompt: String,
    max_new_tokens: u32,
    temperature: f32,
    top_p: f32,
    size: (u32, u32),
    canceled_before: bool,
    canceled_after_progress: bool,
}

#[derive(Default)]
struct CaptionLog {
    loads: usize,
    calls: Vec<CaptionCall>,
}

/// A captioner answering queued replies. When `trip` is set, it trips that job cancel flag mid-call
/// (before its progress event), as a user cancel during decode would.
struct StubCaptioner {
    descriptor: CaptionerDescriptor,
    log: Arc<Mutex<CaptionLog>>,
    replies: Mutex<VecDeque<String>>,
    trip: Option<CancelFlag>,
}

impl Captioner for StubCaptioner {
    fn descriptor(&self) -> &CaptionerDescriptor {
        &self.descriptor
    }
    fn validate(&self, _req: &CaptionRequest) -> gen_core::Result<()> {
        Ok(())
    }
    fn caption(
        &self,
        req: &CaptionRequest,
        on_progress: &mut dyn FnMut(gen_core::Progress),
    ) -> gen_core::Result<CaptionOutput> {
        let canceled_before = req.cancel.is_cancelled();
        if let Some(flag) = &self.trip {
            flag.cancel();
        }
        on_progress(gen_core::Progress::Step {
            current: 1,
            total: 1,
        });
        self.log.lock().unwrap().calls.push(CaptionCall {
            prompt: req.prompt.clone(),
            custom_prompt: req.options.custom_prompt.clone(),
            max_new_tokens: req.sampling.max_new_tokens,
            temperature: req.sampling.temperature,
            top_p: req.sampling.top_p,
            size: (req.image.width, req.image.height),
            canceled_before,
            canceled_after_progress: req.cancel.is_cancelled(),
        });
        if req.cancel.is_cancelled() {
            return Err(gen_core::Error::Canceled);
        }
        Ok(CaptionOutput {
            text: self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .expect("a queued caption"),
            generated_tokens: None,
            finish_reason: None,
        })
    }
}

/// A JoyCaption describer whose loader yields a stub captioner (or fails when `replies` is None).
fn stub_joycaption(
    replies: Option<Vec<String>>,
    trip: Option<CancelFlag>,
) -> (JoyCaptionDescriber, Arc<Mutex<CaptionLog>>) {
    let log = Arc::new(Mutex::new(CaptionLog::default()));
    let loader_log = log.clone();
    let describer = JoyCaptionDescriber::spawn(
        PathBuf::from("/models/joycaption"),
        "describe-job".to_owned(),
        "mlx".to_owned(),
        Box::new(move |id, _spec| {
            assert_eq!(id, JOYCAPTION_REPO);
            loader_log.lock().unwrap().loads += 1;
            let Some(replies) = replies else {
                return Err(gen_core::Error::Msg("missing weights".to_owned()));
            };
            Ok(Box::new(StubCaptioner {
                descriptor: CaptionerDescriptor {
                    id: "fancyfeast/llama-joycaption-beta-one-hf-llava",
                    family: "joycaption",
                    backend: "stub",
                    capabilities: CaptionCapabilities::default(),
                },
                log: loader_log,
                replies: Mutex::new(replies.into()),
                trip,
            }) as Box<dyn Captioner>)
        }),
    );
    (describer, log)
}

#[tokio::test]
async fn joycaption_describes_every_image_with_one_loaded_captioner_and_its_one_turn_prompt() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let (describer, log) = stub_joycaption(
        Some(vec![
            format!("```json\n{}\n```", full_reply("first")),
            format!("The image shows: {}", full_reply("third")),
        ]),
        None,
    );
    let mut job_payload = payload(&stage, None);
    job_payload["model"] = json!(JOYCAPTION_REPO);
    run_job(&stage, job_payload, &describer)
        .await
        .expect("completes");

    let log = log.lock().unwrap();
    assert_eq!(log.loads, 1, "the model loads once for the dataset");
    assert_eq!(log.calls.len(), 2, "item_2 has no file");
    let (prompt, _) = DescribePrompt::for_instruction(DescribeModel::JoyCaption, None);
    for call in &log.calls {
        assert_eq!(call.prompt, prompt.single_turn());
        assert_eq!(
            call.custom_prompt, call.prompt,
            "custom_prompt is the prompt's source"
        );
        assert_eq!(call.max_new_tokens, 1024);
        assert_eq!((call.temperature, call.top_p), (0.6, 0.9));
    }
    assert_eq!(log.calls[0].size, (12, 8));
    assert_eq!(log.calls[1].size, (6, 10));

    let result = terminal(&api, "completed")["result"].clone();
    assert_eq!(result["model"], JOYCAPTION_REPO);
    assert_eq!(
        result["prompt"],
        default_describe_instruction(DescribeModel::JoyCaption)
    );
    let items = stored_items(&api);
    assert_eq!(items.len(), 3);
    for field in DESCRIBE_FIELDS {
        assert_eq!(items[0][field], format!("first {field}"));
        assert_eq!(items[2][field], format!("third {field}"));
    }
    assert_eq!(items[1]["failed"], true);
}

#[tokio::test]
async fn a_joycaption_model_that_cannot_load_fails_the_job() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let (describer, log) = stub_joycaption(None, None);
    let error = run_job(
        &stage,
        one_image_payload(&stage, JOYCAPTION_REPO),
        &describer,
    )
    .await
    .expect_err("a load failure fails the job");
    assert!(matches!(error, WorkerError::Engine(_)), "{error}");
    assert!(
        error
            .to_string()
            .contains("JoyCaption MLX load failed: missing weights"),
        "{error}"
    );
    assert_eq!(log.lock().unwrap().loads, 1);
    assert!(posts(&api).iter().all(|body| body["status"] != "completed"));
}

#[tokio::test]
async fn the_job_cancel_reaches_the_captioner_before_and_during_a_call() {
    // Already canceled when the call starts: the captioner's own flag is tripped up front.
    let (describer, log) = stub_joycaption(Some(vec![]), None);
    let cancel = CancelFlag::new();
    cancel.cancel();
    let image = image::DynamicImage::new_rgb8(4, 4);
    let (prompt, _) = DescribePrompt::for_instruction(DescribeModel::JoyCaption, None);
    let reply = describer
        .describe(image.clone(), &prompt, cancel)
        .await
        .expect("no load error");
    assert!(reply.expect_err("canceled").contains("canceled"));
    assert!(log.lock().unwrap().calls[0].canceled_before);

    // Canceled mid-decode: the next progress event bridges it.
    let cancel = CancelFlag::new();
    let (describer, log) = stub_joycaption(Some(vec![]), Some(cancel.clone()));
    let reply = describer
        .describe(image, &prompt, cancel)
        .await
        .expect("no load error");
    assert!(reply.is_err());
    let call = log.lock().unwrap().calls[0].clone();
    assert!(!call.canceled_before);
    assert!(
        call.canceled_after_progress,
        "the progress callback bridges the cancel"
    );
}

// ── Bounded posts (SW-7082 review) ────────────────────────────────────────────────────────────

/// A large dataset of long descriptions: every progress and terminal post stays the same small
/// size however many images are done, each append carries one bounded item, and the stored items
/// come back complete and in dataset order.
#[tokio::test]
async fn posts_stay_bounded_for_a_large_dataset_and_every_item_is_stored_in_order() {
    const IMAGES: usize = 150;
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let image_path = stage.dataset_root.join("images/item_1.png");
    let mut job_payload = payload(&stage, None);
    job_payload["items"] = Value::Array(
        (0..IMAGES)
            .map(|index| {
                json!({
                    "itemId": format!("item_{index}"),
                    "imagePath": image_path.display().to_string(),
                    "relativePath": format!("images/item_{index}.png"),
                    "assetId": Value::Null,
                })
            })
            .collect(),
    );
    // ~6 KB of text per image: 150 images would be ~900 KB in a cumulative result.
    let long = "word ".repeat(200);
    let describer = StubDescriber::new(
        (0..IMAGES)
            .map(|index| {
                Ok(Ok(reply(
                    &DESCRIBE_FIELDS
                        .iter()
                        .map(|field| (*field, json!(format!("{index} {field} {long}"))))
                        .collect::<Vec<_>>(),
                )))
            })
            .collect(),
    );
    run_job(&stage, job_payload, &describer)
        .await
        .expect("completes");

    // Every post that carries a result carries the same echo (the instruction text included) and
    // counts, so its size is flat across the run instead of growing ~6 KB per image.
    let sizes: Vec<usize> = posts(&api)
        .iter()
        .filter(|body| body["result"].is_object())
        .map(|body| body.to_string().len())
        .collect();
    assert_eq!(
        sizes.len(),
        IMAGES + 1,
        "a running post per image and the terminal post"
    );
    let (smallest, largest) = (*sizes.iter().min().unwrap(), *sizes.iter().max().unwrap());
    assert!(
        largest - smallest < 256,
        "result posts range {smallest}..{largest} bytes; they must not grow with the dataset"
    );
    assert!(largest < 16 * 1024, "{largest} bytes");
    let completed = terminal(&api, "completed");
    assert_eq!(completed["result"]["processedCount"], IMAGES);
    assert!(completed["result"].get("items").is_none());

    let appends = api.appends.lock().unwrap().clone();
    assert_eq!(appends.len(), IMAGES, "one append per image");
    for body in &appends {
        assert_eq!(body["items"].as_array().unwrap().len(), 1);
        assert!(
            body.to_string().len() <= sceneworks_core::jobs_store::MAX_JOB_RESULT_ITEM_BYTES,
            "an append carries one bounded item"
        );
    }
    let items = stored_items(&api);
    let ids: Vec<String> = items
        .iter()
        .map(|item| item["itemId"].as_str().unwrap().to_owned())
        .collect();
    let expected: Vec<String> = (0..IMAGES).map(|index| format!("item_{index}")).collect();
    assert_eq!(ids, expected);
    assert!(items[IMAGES - 1]["description"]
        .as_str()
        .unwrap()
        .starts_with(&format!("{} description word", IMAGES - 1)));
}

/// The worst case one image can produce — every field at its cap, every character one that JSON
/// escapes to six bytes, the longest error — still fits the store's per-item limit, and a field
/// past the cap is cut.
#[test]
fn one_image_can_never_exceed_the_per_item_limit() {
    let escaped = "\u{1}".repeat(MAX_DESCRIBE_FIELD_CHARS * 2);
    let raw = reply(
        &DESCRIBE_FIELDS
            .iter()
            .map(|field| (*field, json!(escaped)))
            .collect::<Vec<_>>(),
    );
    let parsed = parse_described_fields(&raw).expect("parses");
    for field in &parsed.fields {
        assert_eq!(
            field.chars().count(),
            MAX_DESCRIBE_FIELD_CHARS + 1,
            "cut, with an ellipsis"
        );
    }
    let item = DescribeItem {
        item_id: "item_1".to_owned(),
        image_path: PathBuf::from("/data/images/item_1.png"),
        relative_path: "images/item_1.png".to_owned(),
        asset_id: Some("asset-1".to_owned()),
        given: None,
    };
    let described = DescribedItem {
        item: item.clone(),
        size: Some((4096, 4096)),
        outcome: Ok(parsed),
        condensed: Some(Condensed {
            target: "krea_2_turbo".to_owned(),
            limit: 1024,
            text: "\u{1}".repeat(MAX_DESCRIBE_FIELD_CHARS + 1),
            tokens: Some(1024),
            exact: false,
            estimate_reason: Some("\u{1}".repeat(MAX_ITEM_ERROR_CHARS)),
            characters: MAX_DESCRIBE_FIELD_CHARS + 1,
            mentions: 999,
            over: true,
            failed: false,
            notice: Some("\u{1}".repeat(MAX_ITEM_ERROR_CHARS)),
        }),
    };
    let encoded = stored_item_json(&described).to_string().len();
    assert!(
        encoded <= sceneworks_core::jobs_store::MAX_JOB_RESULT_ITEM_BYTES,
        "{encoded} bytes"
    );
    let failed = DescribedItem {
        item,
        size: None,
        outcome: Err("\u{1}".repeat(50_000)),
        condensed: None,
    };
    assert!(
        stored_item_json(&failed).to_string().len()
            <= sceneworks_core::jobs_store::MAX_JOB_RESULT_ITEM_BYTES
    );
}

/// Should an item still exceed the limit (here through an absurd path), it is stored flagged and
/// without its text rather than refused, so the job never fails on the append.
#[test]
fn an_item_over_the_limit_is_stored_flagged_without_its_text() {
    let described = DescribedItem {
        item: DescribeItem {
            item_id: "item_1".to_owned(),
            image_path: PathBuf::from("/data/x.png"),
            relative_path: "\u{1}".repeat(sceneworks_core::jobs_store::MAX_JOB_RESULT_ITEM_BYTES),
            asset_id: None,
            given: None,
        },
        size: Some((10, 20)),
        outcome: Ok(DescribedFields {
            fields: std::array::from_fn(|_| "text".to_owned()),
            notice: None,
        }),
        condensed: None,
    };
    let stored = stored_item_json(&described);
    assert!(stored.to_string().len() <= sceneworks_core::jobs_store::MAX_JOB_RESULT_ITEM_BYTES);
    assert_eq!(stored["itemId"], "item_1");
    assert_eq!(stored["failed"], true);
    assert_eq!(stored["width"], 10);
    assert_eq!(stored["description"], "");
}

// ── Fit to: the condensing step (SW-7163) ─────────────────────────────────────────────────────

#[test]
fn the_condense_section_is_fixed_and_carries_its_rules() {
    let system = condense::condense_system(586);
    assert!(
        !system.contains("{max_words}"),
        "the word target is filled in"
    );
    for rule in [
        "ONE flowing prompt of at most 586 words",
        "covers all seven fields",
        "Every person label",
        "exactly as written",
        "Each person's pose above everything else",
        "own left and right",
        "frame-left and frame-right",
        "relative to the camera",
        "Cut style, camera, lighting and environment detail first",
        "Shorten pose last",
        "no headings, no field names, no lists",
        "no commentary",
        "Thinking is not needed",
    ] {
        assert!(
            system.contains(rule),
            "the condense instruction says {rule:?}"
        );
    }
    // It is never part of either describer's editable default instruction.
    for model in [DescribeModel::VisionCaptioner, DescribeModel::JoyCaption] {
        assert!(!default_describe_instruction(model).contains("ONE flowing prompt"));
    }
}

#[test]
fn person_labels_are_whole_lowercase_noun_underscore_number_words() {
    assert_eq!(
        condense::person_labels(
            "A woman, woman_1, faces man_12; woman_1's hand. Man_2 x_y item_3a"
        ),
        vec!["woman_1", "man_12", "woman_1"]
    );
    assert!(condense::person_labels("the_woman_1 woman_1b woman__1 _1").is_empty());
}

#[test]
fn the_condense_user_turn_is_every_non_empty_field_with_one_pose_line_per_person() {
    let mut fields: [String; DESCRIBE_FIELDS.len()] = Default::default();
    fields[0] = "A woman, woman_1.".to_owned();
    fields[1] = "woman_1 — Body line: upright\nman_1 — Body line: seated".to_owned();
    fields[6] = "A kitchen.".to_owned();
    let user = condense::condense_user(&fields);
    assert!(user.ends_with(
        "Description: A woman, woman_1.\nPose: woman_1 — Body line: upright\nPose: man_1 — Body \
         line: seated\nEnvironment: A kitchen."
    ));
    assert!(!user.contains("Style:"), "an empty field is left out");
}

/// The Vision Captioner reply of one image with one person, woman_1, in every field.
fn labelled_reply() -> String {
    reply(
        &DESCRIBE_FIELDS
            .iter()
            .map(|field| (*field, json!(format!("woman_1 {field}"))))
            .collect::<Vec<_>>(),
    )
}

fn condense_reply(
    text: &str,
    generated_tokens: usize,
) -> WorkerResult<Result<CondenseReply, String>> {
    Ok(Ok(CondenseReply {
        text: text.to_owned(),
        generated_tokens,
        cut_off: false,
    }))
}

/// A target catalog entry declaring `limit` prompt tokens.
fn fit_entry(limit: u64) -> Value {
    json!({
        "id": "krea_2_turbo",
        "name": "Krea 2 Turbo",
        "adapter": "mlx_krea",
        "image": { "maxPromptTokens": limit },
        "downloads": [],
    })
}

/// item_1 only, fit to `entry`.
fn fit_payload(stage: &Stage, entry: Value) -> Value {
    let mut payload = one_image_payload(stage, VISION_CAPTIONER_REPO);
    payload["fitTo"] = entry["id"].clone();
    payload["fitToManifestEntry"] = entry;
    payload
}

/// Counts one token per whitespace-separated word, standing in for the target's own tokenizer.
struct WordCounter;

impl condense::PromptTokenCounter for WordCounter {
    fn count(&self, text: &str) -> Result<usize, String> {
        Ok(text.split_whitespace().count())
    }
}

/// Run the job like `run_job`, with `counter` as the target's exact counter when given.
async fn run_fit_job(
    stage: &Stage,
    payload: Value,
    describer: &dyn BatchDescriber,
    counter: Option<Box<dyn condense::PromptTokenCounter>>,
) -> WorkerResult<()> {
    let api = ApiClient::new(&stage.settings);
    let mut job: JobSnapshot =
        serde_json::from_value(job_value("describe-job", false)).expect("job");
    job.payload = payload.as_object().expect("payload object").clone();
    let mut request = parse_batch_describe_request(&stage.settings, &job.payload)?;
    let fit = request.fit.as_mut().expect("the job has a target");
    match counter {
        Some(counter) => fit.counter = Some(counter),
        None => fit.estimate_reason = Some("Krea 2 Turbo is not installed".to_owned()),
    }
    run_batch_describe(&api, &stage.settings, &job, request, describer).await
}

fn running_messages(api: &StubApi) -> Vec<String> {
    posts(api)
        .iter()
        .filter(|body| body["status"] == "running")
        .map(|body| body["message"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn fit_to_receives_exclusions_and_rejects_a_leaking_shortened_prompt() {
    use sceneworks_core::options::prompt_content::PromptExclusion::ClothingAndAccessories;
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let describer = StubDescriber::new(vec![Ok(Ok(labelled_reply()))])
        .with_condense_replies(vec![condense_reply("woman_1 kneels in boots.", 50)]);
    let mut payload = fit_payload(&stage, fit_entry(1024));
    payload["promptExclusions"] = json!(["clothingAndAccessories"]);
    run_fit_job(&stage, payload, &describer, None)
        .await
        .unwrap();
    let calls = describer.condense_calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].0.contains("MANDATORY CONTENT EXCLUSIONS"));
    assert!(calls[0].1.contains("MANDATORY CONTENT EXCLUSIONS"));
    assert_eq!(
        *describer.condense_exclusions.lock().unwrap(),
        vec![vec![ClothingAndAccessories]]
    );
    let item = &stored_items(&api)[0];
    assert_eq!(item["condensed"]["failed"], true);
    assert_eq!(item["condensed"]["text"], "");
    assert_eq!(item["condensed"]["characters"], 0);
    assert!(item["condensed"]["tokens"].is_null());
    assert_eq!(item["description"], "woman_1 description");
}

#[tokio::test]
async fn a_condensed_prompt_that_fits_first_time_is_stored_beside_the_seven_fields() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let text = "A woman, woman_1, stands upright facing the camera in a kitchen.";
    let describer = StubDescriber::new(vec![Ok(Ok(labelled_reply()))])
        .with_condense_replies(vec![condense_reply(&format!("  {text}\n"), 300)]);
    run_fit_job(
        &stage,
        fit_payload(&stage, fit_entry(1024)),
        &describer,
        None,
    )
    .await
    .expect("job completes");

    let calls = describer.condense_calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 1, "one condensing generation, no retry");
    // An estimate is held to 85% of 1,024 (870); the word target is the tighter bound less 10%.
    assert!(calls[0].0.contains("at most 570 words"), "{}", calls[0].0);
    assert!(calls[0].1.contains("Description: woman_1 description"));
    let item = &stored_items(&api)[0];
    for field in DESCRIBE_FIELDS {
        assert_eq!(
            item[field],
            format!("woman_1 {field}"),
            "the fields stay stored"
        );
    }
    let condensed = &item["condensed"];
    assert_eq!(condensed["target"], "krea_2_turbo");
    assert_eq!(condensed["limitTokens"], 1024);
    assert_eq!(condensed["text"], text, "whitespace is stripped");
    assert_eq!(condensed["tokens"], 300);
    assert_eq!(condensed["tokenCount"], "estimate");
    assert_eq!(condensed["estimateReason"], "Krea 2 Turbo is not installed");
    assert_eq!(condensed["characters"], text.chars().count());
    assert_eq!(condensed["over"], false);
    assert_eq!(condensed["failed"], false);
    assert_eq!(condensed["notice"], Value::Null);
    assert!(
        running_messages(&api).contains(&"Condensing image 1 of 1 for Krea 2 Turbo.".to_owned())
    );
    // The description is checkpointed as provisional before condensing, then replaced in place.
    let appends = api.appends.lock().unwrap().clone();
    assert_eq!(appends.len(), 2);
    assert_eq!(appends[0]["items"][0]["position"], 0);
    assert_eq!(appends[0]["items"][0]["item"]["provisional"], true);
    assert!(appends[0]["items"][0]["item"].get("condensed").is_none());
    assert_eq!(appends[1]["items"][0]["position"], 0);
    assert!(
        item.get("provisional").is_none(),
        "the final item is not provisional"
    );
    assert_eq!(
        terminal(&api, "completed")["result"]["fitTo"],
        "krea_2_turbo"
    );
}

#[tokio::test]
async fn an_exact_count_uses_the_targets_tokenizer_and_the_full_limit() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    // The describer's own count (2,000) would be over; the exact count (4 words) is not.
    let describer = StubDescriber::new(vec![Ok(Ok(labelled_reply()))]).with_condense_replies(vec![
        condense_reply("woman_1 stands upright smiling.", 2_000),
    ]);
    run_fit_job(
        &stage,
        fit_payload(&stage, fit_entry(1024)),
        &describer,
        Some(Box::new(WordCounter)),
    )
    .await
    .expect("job completes");
    let calls = describer.condense_calls.lock().unwrap().clone();
    assert!(calls[0].0.contains("at most 580 words"), "{}", calls[0].0);
    let condensed = &stored_items(&api)[0]["condensed"];
    assert_eq!(condensed["tokens"], 4);
    assert_eq!(condensed["tokenCount"], "exact");
    assert_eq!(condensed["estimateReason"], Value::Null);
    assert_eq!(condensed["over"], false);
}

#[tokio::test]
async fn an_over_long_prompt_is_retried_once_with_a_stricter_target_and_then_fits() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let describer = StubDescriber::new(vec![Ok(Ok(labelled_reply()))]).with_condense_replies(vec![
        condense_reply("woman_1 at great length.", 900),
        condense_reply("woman_1 briefly.", 400),
    ]);
    run_fit_job(
        &stage,
        fit_payload(&stage, fit_entry(1024)),
        &describer,
        None,
    )
    .await
    .expect("job completes");
    let calls = describer.condense_calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 2);
    assert!(calls[1].0.contains("at most 484 words"), "{}", calls[1].0);
    let condensed = &stored_items(&api)[0]["condensed"];
    assert_eq!(condensed["text"], "woman_1 briefly.");
    assert_eq!(condensed["tokens"], 400);
    assert_eq!(condensed["over"], false);
    assert!(running_messages(&api)
        .iter()
        .any(|message| message.contains("again (attempt 2)")));
}

#[tokio::test]
async fn a_prompt_still_over_after_the_retry_is_stored_over_with_a_plain_notice() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let long = format!("woman_1 {}", "word ".repeat(900));
    let describer = StubDescriber::new(vec![Ok(Ok(labelled_reply()))]).with_condense_replies(vec![
        condense_reply(&long, 1_200),
        Ok(Ok(CondenseReply {
            text: long.clone(),
            generated_tokens: 1_100,
            cut_off: true,
        })),
    ]);
    run_fit_job(
        &stage,
        fit_payload(&stage, fit_entry(1024)),
        &describer,
        None,
    )
    .await
    .expect("job completes");
    assert_eq!(
        describer.condense_calls.lock().unwrap().len(),
        2,
        "one retry only"
    );
    let condensed = &stored_items(&api)[0]["condensed"];
    assert_eq!(condensed["over"], true);
    assert_eq!(
        condensed["failed"], false,
        "an over prompt is kept, marked over"
    );
    assert_eq!(condensed["tokens"], 1_100);
    let notice = condensed["notice"].as_str().expect("a notice");
    assert!(
        notice.starts_with("Still over the limit even after one retry"),
        "{notice}"
    );
    assert!(notice.contains("cut off"), "{notice}");
    assert!(
        notice.contains("about 1100 tokens plus room for 1 variable values is over 870"),
        "{notice}"
    );
    assert_eq!(
        condensed["text"]
            .as_str()
            .unwrap()
            .split_whitespace()
            .count(),
        901,
        "never truncated to fit"
    );
}

#[tokio::test]
async fn a_prompt_missing_a_label_is_retried_then_reported_failed() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let describer = StubDescriber::new(vec![Ok(Ok(labelled_reply()))]).with_condense_replies(vec![
        condense_reply("A woman stands.", 100),
        condense_reply("A woman stands upright.", 100),
    ]);
    run_fit_job(
        &stage,
        fit_payload(&stage, fit_entry(1024)),
        &describer,
        None,
    )
    .await
    .expect("job completes");
    assert_eq!(
        describer.condense_calls.lock().unwrap().len(),
        2,
        "retried once"
    );
    let item = &stored_items(&api)[0];
    assert_eq!(item["failed"], false, "the description itself stands");
    let condensed = &item["condensed"];
    assert_eq!(condensed["failed"], true);
    assert!(condensed["notice"]
        .as_str()
        .unwrap()
        .contains("leaves out woman_1 even after one retry"));
}

#[tokio::test]
async fn a_condense_only_job_opens_no_image_and_never_describes() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let mut payload = fit_payload(&stage, fit_entry(1024));
    payload["condenseOnly"] = json!(true);
    // item_2 has no image on disk: a condense-only job never reads it.
    payload["items"] = json!([{
        "itemId": "item_2",
        "imagePath": stage.dataset_root.join("images/item_2.png").display().to_string(),
        "relativePath": "images/item_2.png",
        "assetId": null,
        "width": 640,
        "height": 480,
        "fields": { "description": "An edited woman, woman_1.", "pose": "woman_1 — seated" },
    }]);
    // No describe reply is queued: a describe call would panic the test.
    let describer = StubDescriber::new(Vec::new())
        .with_condense_replies(vec![condense_reply("woman_1 sits, edited.", 50)]);
    run_fit_job(&stage, payload, &describer, None)
        .await
        .expect("job completes");
    assert!(
        describer.calls.lock().unwrap().is_empty(),
        "nothing is described"
    );
    let calls = describer.condense_calls.lock().unwrap().clone();
    assert!(calls[0]
        .1
        .contains("Description: An edited woman, woman_1."));
    let item = &stored_items(&api)[0];
    assert_eq!(item["itemId"], "item_2");
    assert_eq!(
        (item["width"].clone(), item["height"].clone()),
        (json!(640), json!(480))
    );
    assert_eq!(item["description"], "An edited woman, woman_1.");
    assert_eq!(item["style"], "", "a field the row did not send is empty");
    assert_eq!(item["failed"], false);
    assert_eq!(item["condensed"]["text"], "woman_1 sits, edited.");
    assert!(running_messages(&api).contains(&"Condensing image 1 of 1.".to_owned()));
    let completed = terminal(&api, "completed");
    assert_eq!(completed["message"], "Condensed 1 image(s).");
    assert_eq!(completed["result"]["condenseOnly"], true);
}

#[tokio::test]
async fn joycaption_rows_are_never_condensed() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let mut payload = fit_payload(&stage, fit_entry(1024));
    payload["model"] = json!(JOYCAPTION_REPO);
    let describer = StubDescriber::joycaption_like(vec![Ok(Ok(labelled_reply()))]);
    run_fit_job(&stage, payload, &describer, None)
        .await
        .expect("job completes");
    assert!(describer.condense_calls.lock().unwrap().is_empty());
    let item = &stored_items(&api)[0];
    assert_eq!(item["description"], "woman_1 description");
    assert!(item.get("condensed").is_none(), "{item}");
}

#[tokio::test]
async fn a_job_without_a_target_stores_items_without_a_condensed_object() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let describer = StubDescriber::new(vec![Ok(Ok(labelled_reply()))]);
    run_job(
        &stage,
        one_image_payload(&stage, VISION_CAPTIONER_REPO),
        &describer,
    )
    .await
    .expect("job completes");
    assert!(describer.condense_calls.lock().unwrap().is_empty());
    assert!(stored_items(&api)[0].get("condensed").is_none());
    assert_eq!(terminal(&api, "completed")["result"]["fitTo"], Value::Null);
}

#[test]
fn the_limit_comes_from_the_carried_catalog_entry_never_the_request() {
    let stage = stage("http://127.0.0.1:9".to_owned());
    let parse = |payload: Value| {
        parse_batch_describe_request(&stage.settings, payload.as_object().unwrap())
    };
    let mut spoofed = fit_payload(&stage, fit_entry(200));
    spoofed["maxPromptTokens"] = json!(50_000);
    spoofed["limitTokens"] = json!(50_000);
    let request = parse(spoofed).expect("parses");
    let fit = request.fit.expect("a target");
    assert_eq!((fit.model_id.as_str(), fit.limit), ("krea_2_turbo", 200));
    assert_eq!(fit.name, "Krea 2 Turbo");

    let refuse = |payload: Value, expect: &str| match parse(payload) {
        Err(WorkerError::InvalidPayload(message)) => {
            assert!(message.contains(expect), "{message}")
        }
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("refused: {expect}"),
    };
    let mut other_entry = fit_payload(&stage, fit_entry(200));
    other_entry["fitTo"] = json!("krea_2_raw");
    refuse(other_entry, "carries no catalog entry");
    let mut no_limit = fit_payload(&stage, fit_entry(200));
    no_limit["fitToManifestEntry"]["image"] = json!({});
    refuse(no_limit, "declares no image.maxPromptTokens");
    let mut no_target = one_image_payload(&stage, VISION_CAPTIONER_REPO);
    no_target["condenseOnly"] = json!(true);
    refuse(no_target, "need a fitTo target");
    let mut joy = fit_payload(&stage, fit_entry(200));
    joy["model"] = json!(JOYCAPTION_REPO);
    joy["condenseOnly"] = json!(true);
    refuse(joy, "a describer that condenses");
    let mut unknown_field = fit_payload(&stage, fit_entry(200));
    unknown_field["condenseOnly"] = json!(true);
    unknown_field["items"][0]["fields"] = json!({ "mood": "calm" });
    refuse(unknown_field, "unknown field \"mood\"");
    let mut no_fields = fit_payload(&stage, fit_entry(200));
    no_fields["condenseOnly"] = json!(true);
    refuse(no_fields, "has no fields to condense");
}

#[test]
fn the_exact_counter_needs_an_installed_tier_tokenizer_and_a_known_adapter() {
    // The stage's own hub cache, so a Krea tokenizer in the developer's real HF_HOME is not
    // "installed" here.
    let stage = bare_stage();
    let settings = stage.settings.clone();
    let entry = json!({
        "downloads": [{
            "repo": "SceneWorks/krea-2-turbo-mlx",
            "revision": "d009674080cc1bccf2b629d834c34bf5eccdb723",
            "files": ["q8/transformer/*", "q8/tokenizer/*", "../tokenizer/*"],
        }],
    });
    assert!(
        condense::tokenizer_roots(&settings, &entry).is_empty(),
        "nothing installed"
    );
    let payload = json!({ "fitTo": "krea_2_turbo", "fitToManifestEntry": fit_entry(1024) });
    let fit = condense::parse_fit_target(payload.as_object().unwrap())
        .unwrap()
        .unwrap();
    match condense::exact_token_counter(&settings, &fit) {
        Err(reason) => assert_eq!(reason, "Krea 2 Turbo is not installed"),
        Ok(_) => panic!("no tokenizer is installed"),
    }
    let mut unknown = fit;
    unknown.entry["adapter"] = json!("mlx_supra2");
    match condense::exact_token_counter(&settings, &unknown) {
        Err(reason) => assert!(reason.contains("no tokenizer-only counter"), "{reason}"),
        Ok(_) => panic!("no counter for this adapter"),
    }
}

/// The Fit to limit Krea 2 declares is the cap its engine admits prompts against (template prefix
/// included), on this build's own backend, and the catalog says a longer prompt is refused, not
/// truncated (the engine fails loud, sc-9047).
#[test]
fn krea_2_declares_its_engines_prompt_token_cap_and_that_it_refuses_beyond_it() {
    let engine_cap = crate::inference_runtime::converters::krea::MAX_TEXT_TOKENS;
    for id in ["krea_2_turbo", "krea_2_raw"] {
        let entry = Value::Object(crate::test_env::shipped_catalog_entry(id));
        assert_eq!(
            sceneworks_core::dataset_batch_describe::prompt_token_limit(&entry),
            Some(engine_cap),
            "{id}"
        );
        assert_eq!(entry["image"]["promptOverflow"], "refuse", "{id}");
        assert_eq!(
            entry["adapter"], "mlx_krea",
            "{id}: the exact counter keys on it"
        );
    }
}

/// Reports a fixed token count, or fails, standing in for the target's tokenizer.
struct FixedCounter(Option<usize>);

impl condense::PromptTokenCounter for FixedCounter {
    fn count(&self, _text: &str) -> Result<usize, String> {
        self.0.ok_or_else(|| "tokenizer failed".to_owned())
    }
}

#[tokio::test]
async fn a_prompt_that_fits_only_with_bare_labels_is_over_once_values_are_reserved() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    // 1,015 of 1,024 tokens with eight label mentions: 1,015 + 8 × 8 = 1,079 is over.
    let eight = "woman_1 turns; ".repeat(8);
    let describer = StubDescriber::new(vec![Ok(Ok(labelled_reply()))]).with_condense_replies(vec![
        condense_reply(&eight, 100),
        condense_reply(&eight, 100),
    ]);
    run_fit_job(
        &stage,
        fit_payload(&stage, fit_entry(1024)),
        &describer,
        Some(Box::new(FixedCounter(Some(1015)))),
    )
    .await
    .expect("job completes");
    assert_eq!(
        describer.condense_calls.lock().unwrap().len(),
        2,
        "retried once"
    );
    let condensed = &stored_items(&api)[0]["condensed"];
    assert_eq!(condensed["over"], true, "{condensed}");
    assert_eq!(condensed["labelMentions"], 8);
    assert_eq!(condensed["reservedTokens"], 64);
    assert!(condensed["notice"]
        .as_str()
        .unwrap()
        .contains("1015 tokens plus room for 8 variable values is over 1024"));
}

#[tokio::test]
async fn an_invented_label_is_retried_then_reported_failed() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let describer = StubDescriber::new(vec![Ok(Ok(labelled_reply()))]).with_condense_replies(vec![
        condense_reply("woman_1 stands beside person_2.", 50),
        condense_reply("woman_1 stands beside person_2 again.", 50),
    ]);
    run_fit_job(
        &stage,
        fit_payload(&stage, fit_entry(1024)),
        &describer,
        None,
    )
    .await
    .expect("job completes");
    assert_eq!(describer.condense_calls.lock().unwrap().len(), 2);
    let condensed = &stored_items(&api)[0]["condensed"];
    assert_eq!(condensed["failed"], true);
    assert!(condensed["notice"]
        .as_str()
        .unwrap()
        .contains("adds person_2, which the fields do not have"));
}

#[test]
fn a_reply_that_is_not_one_plain_prompt_is_recognised() {
    for (reply, expect) in [
        ("Here is the prompt: woman_1 stands.", "preamble"),
        ("The condensed prompt:\nwoman_1 stands.", "preamble"),
        ("# Prompt\nwoman_1 stands.", "markdown heading"),
        ("- woman_1 stands\n- a kitchen", "list"),
        ("1. woman_1 stands", "list"),
        ("woman_1 stands. Pose: upright.", "field names"),
    ] {
        let problem = condense::shape_problem(reply).unwrap_or_else(|| panic!("{reply:?}"));
        assert!(problem.contains(expect), "{reply:?}: {problem}");
    }
    for plain in [
        "A woman, woman_1, stands upright in a kitchen, her left hand on the counter.",
        "woman_1 strikes a pose: arms raised, chin up.",
    ] {
        assert_eq!(condense::shape_problem(plain), None, "{plain:?}");
    }
}

#[tokio::test]
async fn a_preamble_reply_is_retried_and_a_plain_one_is_kept() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let describer = StubDescriber::new(vec![Ok(Ok(labelled_reply()))]).with_condense_replies(vec![
        condense_reply("Here is the prompt: woman_1 stands.", 50),
        condense_reply("woman_1 stands.", 50),
    ]);
    run_fit_job(
        &stage,
        fit_payload(&stage, fit_entry(1024)),
        &describer,
        None,
    )
    .await
    .expect("job completes");
    assert_eq!(describer.condense_calls.lock().unwrap().len(), 2);
    let condensed = &stored_items(&api)[0]["condensed"];
    assert_eq!(condensed["text"], "woman_1 stands.");
    assert_eq!(condensed["failed"], false);
}

#[tokio::test]
async fn a_reply_the_exact_counter_cannot_count_is_held_to_the_estimate_bound() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    // 900 describer tokens fits 1,024 but not the 870 estimate bound.
    let describer = StubDescriber::new(vec![Ok(Ok(labelled_reply()))]).with_condense_replies(vec![
        condense_reply("woman_1 stands.", 900),
        condense_reply("woman_1 stands.", 900),
    ]);
    run_fit_job(
        &stage,
        fit_payload(&stage, fit_entry(1024)),
        &describer,
        Some(Box::new(FixedCounter(None))),
    )
    .await
    .expect("job completes");
    let condensed = &stored_items(&api)[0]["condensed"];
    assert_eq!(condensed["tokenCount"], "estimate");
    assert_eq!(condensed["over"], true);
    assert!(condensed["notice"]
        .as_str()
        .unwrap()
        .contains("is over 870"));
}

#[tokio::test]
async fn a_measure_only_job_counts_edited_prompts_without_any_generation() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let mut payload = fit_payload(&stage, fit_entry(1024));
    payload["measureOnly"] = json!(true);
    payload["items"] = json!([{
        "itemId": "item_2",
        "imagePath": stage.dataset_root.join("images/item_2.png").display().to_string(),
        "relativePath": "images/item_2.png",
        "width": 640,
        "height": 480,
        "notice": "The reply reached the length limit: the pose is missing.",
        "fields": { "description": "A woman, woman_1." },
        "condensedText": "woman_1 sits by the window, edited by hand.",
    }]);
    // Neither a describe nor a condense reply is queued: either call would panic the test.
    let describer = StubDescriber::new(Vec::new());
    run_fit_job(&stage, payload, &describer, Some(Box::new(WordCounter)))
        .await
        .expect("job completes");
    assert!(describer.calls.lock().unwrap().is_empty());
    assert!(describer.condense_calls.lock().unwrap().is_empty());
    let item = &stored_items(&api)[0];
    assert_eq!(
        item["notice"],
        "The reply reached the length limit: the pose is missing."
    );
    let condensed = &item["condensed"];
    assert_eq!(
        condensed["text"],
        "woman_1 sits by the window, edited by hand."
    );
    assert_eq!(condensed["tokens"], 8);
    assert_eq!(condensed["tokenCount"], "exact");
    assert_eq!(condensed["over"], false);
    assert_eq!(condensed["failed"], false);
    assert_eq!(
        terminal(&api, "completed")["message"],
        "Measured 1 image(s)."
    );
}

#[tokio::test]
async fn a_measure_only_job_without_the_targets_tokenizer_leaves_the_prompt_unmeasured() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let mut payload = fit_payload(&stage, fit_entry(1024));
    payload["measureOnly"] = json!(true);
    payload["items"][0]["fields"] = json!({ "description": "A woman, woman_1." });
    payload["items"][0]["condensedText"] = json!("woman_1 sits.");
    run_fit_job(&stage, payload, &StubDescriber::new(Vec::new()), None)
        .await
        .expect("job completes");
    let condensed = &stored_items(&api)[0]["condensed"];
    assert_eq!(condensed["tokens"], Value::Null);
    assert_eq!(condensed["over"], false);
}

#[test]
fn condense_only_rows_are_capped_in_total_and_never_empty() {
    let stage = stage("http://127.0.0.1:9".to_owned());
    let refuse = |fields: Value, expect: &str| {
        let mut payload = fit_payload(&stage, fit_entry(1024));
        payload["condenseOnly"] = json!(true);
        payload["items"][0]["fields"] = fields;
        match parse_batch_describe_request(&stage.settings, payload.as_object().unwrap()) {
            Err(WorkerError::InvalidPayload(message)) => {
                assert!(message.contains(expect), "{message}")
            }
            Err(other) => panic!("{other:?}"),
            Ok(_) => panic!("refused: {expect}"),
        }
    };
    let big = "x".repeat(MAX_DESCRIBE_FIELD_CHARS);
    refuse(
        json!({ "description": big, "pose": big, "style": "y" }),
        "more than 32000",
    );
    refuse(
        json!({ "description": "  ", "pose": "" }),
        "no text in any field",
    );
}

/// Fails the whole job on its condensing call, as a model that cannot load does.
struct LoadFailsOnCondense;

impl BatchDescriber for LoadFailsOnCondense {
    fn describe(
        &self,
        _: image::DynamicImage,
        _: &DescribePrompt,
        _: CancelFlag,
    ) -> DescribeFuture {
        Box::pin(async { Ok(Ok(labelled_reply())) })
    }

    fn condenses(&self) -> bool {
        true
    }

    fn condense(
        &self,
        _: String,
        _: String,
        _: String,
        _: CancelFlag,
        _: Vec<sceneworks_core::options::prompt_content::PromptExclusion>,
    ) -> CondenseFuture {
        Box::pin(async {
            Err(WorkerError::Engine(
                "Vision Captioner load failed".to_owned(),
            ))
        })
    }
}

#[tokio::test]
async fn a_model_failure_while_condensing_keeps_the_image_just_described() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let result = run_fit_job(
        &stage,
        fit_payload(&stage, fit_entry(1024)),
        &LoadFailsOnCondense,
        None,
    )
    .await;
    assert!(result.is_err(), "the job fails with the model");
    let item = &stored_items(&api)[0];
    assert_eq!(item["description"], "woman_1 description");
    assert!(item.get("condensed").is_none());
}

/// The real job entry point with neither the describer nor the target installed: a measure-only
/// job resolves no describer (it would fail "not cached" if it tried), fetches nothing, and
/// leaves the edited prompt "not measured".
#[tokio::test]
async fn a_measure_only_job_runs_without_the_describer_or_the_targets_tokenizer() {
    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let mut payload = fit_payload(&stage, fit_entry(1024));
    payload["measureOnly"] = json!(true);
    payload["fitToManifestEntry"]["downloads"] = json!([{
        "repo": "SceneWorks/krea-2-turbo-mlx",
        "revision": "d009674080cc1bccf2b629d834c34bf5eccdb723",
        "files": ["q8/tokenizer/*"],
    }]);
    payload["items"][0]["fields"] = json!({ "description": "A woman, woman_1." });
    payload["items"][0]["condensedText"] = json!("woman_1 sits.");
    let mut job: JobSnapshot =
        serde_json::from_value(job_value("describe-job", false)).expect("job");
    job.payload = payload.as_object().expect("payload object").clone();
    run_dataset_batch_describe_job(&ApiClient::new(&stage.settings), &stage.settings, &job)
        .await
        .expect("a measure-only job needs no describer");
    let condensed = &stored_items(&api)[0]["condensed"];
    assert_eq!(condensed["tokens"], Value::Null, "not measured");
    assert_eq!(condensed["estimateReason"], "Krea 2 Turbo is not installed");
    assert!(
        !stage.settings.data_dir.join("huggingface").exists()
            || std::fs::read_dir(stage.settings.data_dir.join("huggingface"))
                .map(|mut entries| entries.next().is_none())
                .unwrap_or(true),
        "nothing was downloaded"
    );
}

#[test]
fn vision_describe_and_condense_propagate_cancellation_instead_of_coercing_to_item_error() {
    use gen_core::core_llm::{
        Error as LlmError, StreamEvent, TextLlm, TextLlmCapabilities, TextLlmDescriptor,
        TextLlmOutput, TextLlmRequest,
    };
    use sceneworks_core::options::prompt_content::PromptExclusion;
    use std::sync::OnceLock;

    enum StubOutcome {
        Canceled,
        EngineBoom,
    }

    struct StubTextLlm(StubOutcome);

    impl TextLlm for StubTextLlm {
        fn descriptor(&self) -> &TextLlmDescriptor {
            static DESC: OnceLock<TextLlmDescriptor> = OnceLock::new();
            DESC.get_or_init(|| TextLlmDescriptor {
                id: "stub".to_owned(),
                family: "stub".to_owned(),
                backend: "stub".to_owned(),
                capabilities: TextLlmCapabilities::default(),
            })
        }

        fn validate(&self, _req: &TextLlmRequest) -> gen_core::core_llm::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _req: &TextLlmRequest,
            _on_event: &mut dyn FnMut(StreamEvent),
        ) -> gen_core::core_llm::Result<TextLlmOutput> {
            match self.0 {
                StubOutcome::Canceled => Err(LlmError::Canceled),
                StubOutcome::EngineBoom => Err(LlmError::Msg("boom".to_owned())),
            }
        }
    }

    let tally = crate::block_draft::SharedDecodeTally::default();
    let image = gen_core::core_llm::ImageRef {
        width: 2,
        height: 2,
        pixels: vec![0; 2 * 2 * 3],
    };

    // 1. Direct `core_llm::Error::Canceled` from `generate_text` propagates as `WorkerError::Canceled`
    // in both `describe` and `condense` (even with `exclusions` empty AND non-empty).
    for exclusions in [vec![], vec![PromptExclusion::Style]] {
        let mut req = describe_request(
            None,
            "sys".to_owned(),
            "usr".to_owned(),
            image.clone(),
            &describer_capabilities(false),
            DescribeReviewMode::Fast,
            CancelFlag::new(),
            Default::default(),
        );
        let err = run_vision_describe_on_model(
            &StubTextLlm(StubOutcome::Canceled),
            "Vision Captioner",
            "describe-job",
            &mut req,
            &exclusions,
            false,
            &tally,
            None,
        )
        .expect_err("describe must propagate WorkerError::Canceled");
        assert!(matches!(err, WorkerError::Canceled(_)), "{err:?}");

        let mut condense_req = condense_request(
            None,
            "sys".to_owned(),
            "usr".to_owned(),
            CancelFlag::new(),
            Default::default(),
        );
        let err = run_vision_condense_on_model(
            &StubTextLlm(StubOutcome::Canceled),
            "Vision Captioner",
            "describe-job",
            &mut condense_req,
            &exclusions,
            "Description: scene",
            &tally,
            None,
        )
        .expect_err("condense must propagate WorkerError::Canceled");
        assert!(matches!(err, WorkerError::Canceled(_)), "{err:?}");
    }

    // 2. Pre-tripped `CancelFlag` caught inside `generate_checked` / `generate_checked_with_source`
    // (when exclusions are active) also propagates as `WorkerError::Canceled`.
    let canceled = CancelFlag::new();
    canceled.cancel();
    let mut req = describe_request(
        None,
        "sys".to_owned(),
        "usr".to_owned(),
        image,
        &describer_capabilities(false),
        DescribeReviewMode::Fast,
        canceled.clone(),
        Default::default(),
    );
    let err = run_vision_describe_on_model(
        &StubTextLlm(StubOutcome::EngineBoom),
        "Vision Captioner",
        "describe-job",
        &mut req,
        &[PromptExclusion::Style],
        false,
        &tally,
        None,
    )
    .expect_err("generate_checked pre-cancel must propagate WorkerError::Canceled");
    assert!(matches!(err, WorkerError::Canceled(_)), "{err:?}");

    let mut condense_req = condense_request(
        None,
        "sys".to_owned(),
        "usr".to_owned(),
        canceled,
        Default::default(),
    );
    let err = run_vision_condense_on_model(
        &StubTextLlm(StubOutcome::EngineBoom),
        "Vision Captioner",
        "describe-job",
        &mut condense_req,
        &[PromptExclusion::Style],
        "Description: scene",
        &tally,
        None,
    )
    .expect_err("generate_checked_with_source pre-cancel must propagate WorkerError::Canceled");
    assert!(matches!(err, WorkerError::Canceled(_)), "{err:?}");

    // 3. An ordinary non-cancel engine error still returns `Ok(Err("<name> generation failed: ..."))`.
    let mut condense_req = condense_request(
        None,
        "sys".to_owned(),
        "usr".to_owned(),
        CancelFlag::new(),
        Default::default(),
    );
    let outcome = run_vision_condense_on_model(
        &StubTextLlm(StubOutcome::EngineBoom),
        "Vision Captioner",
        "describe-job",
        &mut condense_req,
        &[],
        "Description: scene",
        &tally,
        None,
    )
    .expect("non-cancel error returns Ok(Err(...))");
    assert_eq!(
        outcome.expect_err("item error"),
        "Vision Captioner generation failed: boom"
    );
}

#[test]
fn dataset_describers_process_one_row_at_a_time_including_tiered_describers() {
    let tiered = sceneworks_core::dataset_batch_describe::TIERED_DESCRIBERS
        .iter()
        .map(DescribeModel::Tiered);
    for model in tiered.chain([DescribeModel::VisionCaptioner, DescribeModel::Loop]) {
        let other = VisionCaptionerDescriber::new(
            model,
            PathBuf::from("/weights/other"),
            "job-other".to_owned(),
        );
        assert_eq!(other.batch_chunk_size(), 1, "{model:?} stays sequential");
    }
    assert_eq!(NoDescriber.batch_chunk_size(), 1);
}

#[test]
fn vision_batch_describe_and_condense_dispatch_generate_batch_with_content_guard_isolation_and_cancel(
) {
    use gen_core::core_llm::{
        DecodeReport, Error as LlmError, FinishReason, ProposerKind, StreamEvent, TextLlm,
        TextLlmCapabilities, TextLlmDescriptor, TextLlmOutput, TextLlmRequest, Usage,
    };
    use sceneworks_core::options::prompt_content::PromptExclusion;
    use std::sync::OnceLock;

    struct StubBatchTextLlm {
        batch_sizes: Mutex<Vec<usize>>,
        batch_outcomes: Mutex<VecDeque<Vec<gen_core::core_llm::Result<TextLlmOutput>>>>,
        single_replies: Mutex<VecDeque<gen_core::core_llm::Result<TextLlmOutput>>>,
    }

    impl TextLlm for StubBatchTextLlm {
        fn descriptor(&self) -> &TextLlmDescriptor {
            static DESC: OnceLock<TextLlmDescriptor> = OnceLock::new();
            DESC.get_or_init(|| TextLlmDescriptor {
                id: "stub-batch".to_owned(),
                family: "qwen3_5".to_owned(),
                backend: "stub".to_owned(),
                capabilities: TextLlmCapabilities::default(),
            })
        }

        fn validate(&self, _req: &TextLlmRequest) -> gen_core::core_llm::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _req: &TextLlmRequest,
            _on_event: &mut dyn FnMut(StreamEvent),
        ) -> gen_core::core_llm::Result<TextLlmOutput> {
            self.single_replies
                .lock()
                .unwrap()
                .pop_front()
                .expect("expected queued single generate reply")
        }

        fn generate_batch(
            &self,
            reqs: &[TextLlmRequest],
            on_event: &mut dyn FnMut(usize, StreamEvent),
        ) -> Vec<gen_core::core_llm::Result<TextLlmOutput>> {
            self.batch_sizes.lock().unwrap().push(reqs.len());
            for i in 0..reqs.len() {
                on_event(
                    i,
                    StreamEvent::Token {
                        id: 1,
                        text: "tok".to_owned(),
                        index: 0,
                        channel: gen_core::core_llm::Channel::Content,
                    },
                );
            }
            self.batch_outcomes
                .lock()
                .unwrap()
                .pop_front()
                .expect("expected queued batch outcomes")
        }
    }

    let ok_output = |text: &str, tokens: u32| {
        Ok(TextLlmOutput {
            text: text.to_owned(),
            usage: Usage {
                prompt_tokens: 10,
                generated_tokens: tokens,
            },
            finish_reason: Some(FinishReason::Stop),
            decode: Some(DecodeReport {
                proposer: ProposerKind::None,
                path: "continuous".to_owned(),
                verify_steps: tokens as u64,
                accepted_tokens: tokens as u64,
                ..Default::default()
            }),
            ..Default::default()
        })
    };

    let model = StubBatchTextLlm {
        batch_sizes: Mutex::new(Vec::new()),
        batch_outcomes: Mutex::new(VecDeque::from([
            // Describe batch of 3: slot 0 clean, slot 1 has Style leak -> edited via single generate,
            // slot 2 hits non-cancel engine error (isolated).
            vec![
                ok_output(&reply(&[("description", json!("clean sunset"))]), 12),
                ok_output(
                    &reply(&[("description", json!("high contrast portrait"))]),
                    14,
                ),
                Err(LlmError::Msg("slot2 boom".to_owned())),
            ],
            // Condense batch of 2: both succeed cleanly.
            vec![
                ok_output("woman_1 stands on a rocky coast.", 9),
                ok_output("a red house under a blue sky.", 8),
            ],
            // Cancel batch: slot 0 ok, slot 1 canceled -> whole call propagates WorkerError::Canceled
            // with ZERO telemetry pollution or follow-up generate() calls even with active exclusions.
            vec![
                ok_output(&reply(&[("description", json!("ok"))]), 5),
                Err(LlmError::Canceled),
            ],
            // Mid-batch continuous cancel (`FinishReason::Cancelled` on trailing slot).
            vec![
                ok_output(&reply(&[("description", json!("ok"))]), 5),
                Ok(TextLlmOutput {
                    text: String::new(),
                    usage: Usage {
                        prompt_tokens: 10,
                        generated_tokens: 0,
                    },
                    finish_reason: Some(FinishReason::Cancelled),
                    ..Default::default()
                }),
            ],
            // Condense cancel batch (`FinishReason::Cancelled`).
            vec![Ok(TextLlmOutput {
                text: String::new(),
                usage: Usage {
                    prompt_tokens: 10,
                    generated_tokens: 0,
                },
                finish_reason: Some(FinishReason::Cancelled),
                ..Default::default()
            })],
        ])),
        single_replies: Mutex::new(VecDeque::from([
            // Content-guard text-only edit pass for slot 0 (exclusions active triggers 1 edit pass)
            // and slot 1 (removes "high contrast").
            ok_output(&reply(&[("description", json!("clean sunset edited"))]), 11),
            ok_output(&reply(&[("description", json!("portrait edited"))]), 11),
        ])),
    };

    let tally = crate::block_draft::SharedDecodeTally::default();
    let image = gen_core::core_llm::ImageRef {
        width: 2,
        height: 2,
        pixels: vec![0; 2 * 2 * 3],
    };
    let mut describe_reqs: Vec<_> = (0..3)
        .map(|i| {
            describe_request(
                Some(gen_core::core_llm::Speculative::Auto),
                "sys".to_owned(),
                format!("usr {i}"),
                image.clone(),
                &describer_capabilities(false),
                DescribeReviewMode::Fast,
                CancelFlag::new(),
                Default::default(),
            )
        })
        .collect();
    let desc_results = run_vision_describe_batch_on_model(
        &model,
        "Qwen3.8 27B describer",
        "batch-job",
        &mut describe_reqs,
        &[PromptExclusion::Style],
        false,
        &tally,
        None,
    )
    .expect("batch describe succeeds with isolated slot error");
    assert_eq!(desc_results.len(), 3);
    assert!(desc_results[0]
        .as_ref()
        .unwrap()
        .contains("clean sunset edited"));
    assert!(desc_results[1]
        .as_ref()
        .unwrap()
        .contains("portrait edited"));
    assert_eq!(
        desc_results[2].as_ref().unwrap_err(),
        "Qwen3.8 27B describer generation failed: slot2 boom"
    );

    let condense_items = vec![
        CondenseBatchInput {
            system: "condense sys".to_owned(),
            user: "Description: woman_1".to_owned(),
            source: "Description: woman_1".to_owned(),
            exclusions: Vec::new(),
        },
        CondenseBatchInput {
            system: "condense sys".to_owned(),
            user: "Description: red house".to_owned(),
            source: "Description: red house".to_owned(),
            exclusions: Vec::new(),
        },
    ];
    let mut condense_reqs: Vec<_> = condense_items
        .iter()
        .map(|item| {
            condense_request(
                Some(gen_core::core_llm::Speculative::Auto),
                item.system.clone(),
                item.user.clone(),
                CancelFlag::new(),
                Default::default(),
            )
        })
        .collect();
    let condense_results = run_vision_condense_batch_on_model(
        &model,
        "Qwen3.8 27B describer",
        "batch-job",
        &mut condense_reqs,
        &condense_items,
        &tally,
        None,
    )
    .expect("batch condense succeeds");
    assert_eq!(condense_results.len(), 2);
    assert_eq!(
        condense_results[0].as_ref().unwrap().text,
        "woman_1 stands on a rocky coast."
    );
    assert_eq!(condense_results[0].as_ref().unwrap().generated_tokens, 9);
    assert_eq!(
        condense_results[1].as_ref().unwrap().text,
        "a red house under a blue sky."
    );

    // Cancellation on any slot propagates as WorkerError::Canceled BEFORE telemetry or content-guard
    // follow-up calls (both explicit `Error::Canceled` and mid-batch `FinishReason::Cancelled`).
    for case in ["err_canceled", "finish_reason_cancelled"] {
        let mut cancel_desc_reqs: Vec<_> = (0..2)
            .map(|_| {
                describe_request(
                    None,
                    "sys".to_owned(),
                    "usr".to_owned(),
                    image.clone(),
                    &describer_capabilities(false),
                    DescribeReviewMode::Fast,
                    CancelFlag::new(),
                    Default::default(),
                )
            })
            .collect();
        let err = run_vision_describe_batch_on_model(
            &model,
            "Qwen3.8 27B describer",
            "batch-job",
            &mut cancel_desc_reqs,
            // Active exclusions would trigger `model.generate` on slot 0 (panicking on empty
            // `single_replies`) if full-batch cancel were not checked up front.
            &[PromptExclusion::Style],
            false,
            &tally,
            None,
        )
        .expect_err(&format!(
            "{case}: slot cancel must propagate WorkerError::Canceled"
        ));
        assert!(matches!(err, WorkerError::Canceled(_)), "{case}: {err:?}");
    }

    let cancel_condense_items = vec![condense_items[0].clone()];
    let mut cancel_condense_reqs = vec![condense_request(
        None,
        "sys".to_owned(),
        "usr".to_owned(),
        CancelFlag::new(),
        Default::default(),
    )];
    let err = run_vision_condense_batch_on_model(
        &model,
        "Qwen3.8 27B describer",
        "batch-job",
        &mut cancel_condense_reqs,
        &cancel_condense_items,
        &tally,
        None,
    )
    .expect_err("condense slot cancel must propagate WorkerError::Canceled");
    assert!(matches!(err, WorkerError::Canceled(_)), "{err:?}");

    assert_eq!(*model.batch_sizes.lock().unwrap(), vec![3, 2, 2, 2, 1]);
    let record = tally.lock().unwrap().record();
    // Exact count: 2 successful batch describes + 2 content-guard edits = 4 (0 from canceled batches).
    assert_eq!(record["describe"]["generations"], 4);
    assert_eq!(record["condense"]["generations"], 2);
}

#[tokio::test]
async fn chunked_batch_describe_and_condense_preserves_order_retries_isolation_and_cancel() {
    struct ChunkedStubDescriber {
        chunk_size: usize,
        describe_chunks: Mutex<Vec<usize>>,
        condense_chunks: Mutex<Vec<usize>>,
        fail_first_condense_slot: AtomicBool,
        cancel_after_chunks: Option<usize>,
        api_cancel: Option<Arc<AtomicBool>>,
    }

    impl BatchDescriber for ChunkedStubDescriber {
        fn batch_chunk_size(&self) -> usize {
            self.chunk_size
        }

        fn describe(
            &self,
            _: image::DynamicImage,
            _: &DescribePrompt,
            _: CancelFlag,
        ) -> DescribeFuture {
            panic!("chunked multi-image job must call describe_batch, not single describe")
        }

        fn describe_batch(
            &self,
            images: Vec<image::DynamicImage>,
            _: &DescribePrompt,
            _: CancelFlag,
        ) -> DescribeBatchFuture {
            let mut log = self.describe_chunks.lock().unwrap();
            let base: usize = log.iter().sum();
            log.push(images.len());
            let chunks_seen = log.len();
            if let (Some(limit), Some(flag)) = (self.cancel_after_chunks, &self.api_cancel) {
                if chunks_seen >= limit {
                    flag.store(true, Ordering::SeqCst);
                }
            }
            let replies: Vec<Result<String, String>> = (0..images.len())
                .map(|i| {
                    Ok(reply(&[(
                        "description",
                        json!(format!("woman_1 scene {}", base + i)),
                    )]))
                })
                .collect();
            Box::pin(async move { Ok(replies) })
        }

        fn condenses(&self) -> bool {
            true
        }

        fn condense_batch(
            &self,
            items: Vec<CondenseBatchInput>,
            _: CancelFlag,
        ) -> CondenseBatchFuture {
            self.condense_chunks.lock().unwrap().push(items.len());
            let mut replies: Vec<Result<CondenseReply, String>> = Vec::with_capacity(items.len());
            for (idx, item) in items.into_iter().enumerate() {
                if idx == 0 && self.fail_first_condense_slot.swap(false, Ordering::SeqCst) {
                    // First item in chunk 1 returns a malformed preamble -> triggers 1-item retry batch.
                    replies.push(Ok(CondenseReply {
                        text: "Here is the prompt:\nwoman_1".to_owned(),
                        generated_tokens: 12,
                        cut_off: false,
                    }));
                } else {
                    replies.push(Ok(CondenseReply {
                        text: format!("woman_1 condensed ({})", item.source.len()),
                        generated_tokens: 20,
                        cut_off: false,
                    }));
                }
            }
            Box::pin(async move { Ok(replies) })
        }
    }

    // 1. 20 images (with item_2 unreadable) run in chunks of 8 -> describe batches [7, 8, 4],
    //    condense batches [7, 1 (retry only slot 0), 8, 4], exact order 0..20 preserved.
    let (url, api) = spawn_stub_api().await;
    let stage_dir = stage(url);
    let good_img = stage_dir.dataset_root.join("images/item_1.png");
    let bad_img = stage_dir.dataset_root.join("images/broken.png");
    std::fs::write(&bad_img, b"not a valid png").unwrap();
    let mut job_payload = fit_payload(&stage_dir, fit_entry(1024));
    job_payload["items"] = Value::Array(
        (0..20)
            .map(|i| {
                let path = if i == 2 { &bad_img } else { &good_img };
                json!({
                    "itemId": format!("item_{i}"),
                    "imagePath": path.display().to_string(),
                    "relativePath": format!("images/item_{i}.png"),
                    "assetId": Value::Null,
                })
            })
            .collect(),
    );
    let describer = ChunkedStubDescriber {
        chunk_size: TEST_BATCH_DESCRIBE_CHUNK_SIZE,
        describe_chunks: Mutex::new(Vec::new()),
        condense_chunks: Mutex::new(Vec::new()),
        fail_first_condense_slot: AtomicBool::new(true),
        cancel_after_chunks: None,
        api_cancel: None,
    };
    run_fit_job(&stage_dir, job_payload.clone(), &describer, None)
        .await
        .expect("20-image chunked describe + condense completes");

    assert_eq!(*describer.describe_chunks.lock().unwrap(), vec![7, 8, 4]);
    assert_eq!(*describer.condense_chunks.lock().unwrap(), vec![7, 1, 8, 4]);
    let completed = terminal(&api, "completed");
    assert_eq!(completed["result"]["processedCount"], 20);
    assert_eq!(completed["result"]["describedCount"], 19);
    assert_eq!(completed["result"]["failedCount"], 1);
    let items = stored_items(&api);
    assert_eq!(items.len(), 20);
    for (i, item) in items.iter().enumerate() {
        assert_eq!(item["itemId"], format!("item_{i}"));
        if i == 2 {
            assert_eq!(item["failed"], true);
            assert!(item.get("condensed").is_none());
        } else {
            assert_eq!(item["failed"], false);
            assert_eq!(item["condensed"]["failed"], false);
            assert!(item["condensed"]["text"]
                .as_str()
                .unwrap()
                .starts_with("woman_1 condensed"));
        }
    }

    // 2. Cancel between chunk 1 (8 images) and chunk 2 stops cleanly with 8 processed items kept.
    let (url2, api2) = spawn_stub_api().await;
    let stage2 = stage(url2);
    let good_img2 = stage2.dataset_root.join("images/item_1.png");
    let mut payload2 = payload(&stage2, None);
    payload2["items"] = Value::Array(
        (0..16)
            .map(|i| {
                json!({
                    "itemId": format!("item_{i}"),
                    "imagePath": good_img2.display().to_string(),
                    "relativePath": format!("images/item_{i}.png"),
                    "assetId": Value::Null,
                })
            })
            .collect(),
    );
    let canceling = ChunkedStubDescriber {
        chunk_size: TEST_BATCH_DESCRIBE_CHUNK_SIZE,
        describe_chunks: Mutex::new(Vec::new()),
        condense_chunks: Mutex::new(Vec::new()),
        fail_first_condense_slot: AtomicBool::new(false),
        cancel_after_chunks: Some(1),
        api_cancel: Some(Arc::clone(&api2.cancel)),
    };
    let err = run_job(&stage2, payload2, &canceling)
        .await
        .expect_err("canceled after chunk 1");
    assert!(matches!(err, WorkerError::Canceled(_)), "{err:?}");
    assert_eq!(*canceling.describe_chunks.lock().unwrap(), vec![8]);
    assert_eq!(stored_items(&api2).len(), 8);

    // 3. CondenseOnly through the chunked path isolates per-slot condense errors and applies the
    //    exclusion-leak fallback (`sanitize_condensed`).
    struct ChunkedCondenseOnlyDescriber {
        condense_chunks: Mutex<Vec<usize>>,
    }

    impl BatchDescriber for ChunkedCondenseOnlyDescriber {
        fn batch_chunk_size(&self) -> usize {
            TEST_BATCH_DESCRIBE_CHUNK_SIZE
        }
        fn describe(
            &self,
            _: image::DynamicImage,
            _: &DescribePrompt,
            _: CancelFlag,
        ) -> DescribeFuture {
            panic!("condense-only must not describe")
        }
        fn condenses(&self) -> bool {
            true
        }
        fn condense_batch(
            &self,
            items: Vec<CondenseBatchInput>,
            _: CancelFlag,
        ) -> CondenseBatchFuture {
            self.condense_chunks.lock().unwrap().push(items.len());
            let mut out = Vec::with_capacity(items.len());
            for (idx, _) in items.into_iter().enumerate() {
                match idx {
                    0 => out.push(Ok(CondenseReply {
                        text: "woman_1 clean prompt.".to_owned(),
                        generated_tokens: 10,
                        cut_off: false,
                    })),
                    1 => out.push(Err("condense slot error".to_owned())),
                    _ => out.push(Ok(CondenseReply {
                        text: "woman_1 kneels in boots.".to_owned(),
                        generated_tokens: 10,
                        cut_off: false,
                    })),
                }
            }
            Box::pin(async move { Ok(out) })
        }
    }

    let (url3, api3) = spawn_stub_api().await;
    let stage3 = stage(url3);
    let mut payload3 = fit_payload(&stage3, fit_entry(1024));
    payload3["condenseOnly"] = json!(true);
    payload3["promptExclusions"] = json!(["clothingAndAccessories"]);
    payload3["items"] = Value::Array(
        (0..3)
            .map(|i| {
                json!({
                    "itemId": format!("row_{i}"),
                    "imagePath": stage3.dataset_root.join("images/item_1.png").display().to_string(),
                    "relativePath": format!("images/row_{i}.png"),
                    "assetId": Value::Null,
                    "fields": { "description": format!("woman_1 row {i}") },
                })
            })
            .collect(),
    );
    let condense_only = ChunkedCondenseOnlyDescriber {
        condense_chunks: Mutex::new(Vec::new()),
    };
    run_fit_job(&stage3, payload3, &condense_only, None)
        .await
        .expect("chunked condense-only completes");
    assert_eq!(*condense_only.condense_chunks.lock().unwrap(), vec![3]);
    let stored3 = stored_items(&api3);
    assert_eq!(stored3.len(), 3);
    assert_eq!(stored3[0]["condensed"]["failed"], false);
    assert_eq!(stored3[0]["condensed"]["text"], "woman_1 clean prompt.");
    assert_eq!(stored3[1]["condensed"]["failed"], true);
    assert!(stored3[1]["condensed"]["notice"]
        .as_str()
        .unwrap()
        .contains("condense slot error"));
    assert_eq!(stored3[2]["condensed"]["failed"], true);
    assert!(stored3[2]["condensed"]["notice"]
        .as_str()
        .unwrap()
        .contains("excluded content"));

    // 4. Cancel during condense_fields_batch in RunMode::Describe with mixed ok/failed items keeps
    //    described counts aligned with the provisionally stored chunk items.
    struct CancelDuringCondenseDescriber;
    impl BatchDescriber for CancelDuringCondenseDescriber {
        fn batch_chunk_size(&self) -> usize {
            TEST_BATCH_DESCRIBE_CHUNK_SIZE
        }
        fn describe(
            &self,
            _: image::DynamicImage,
            _: &DescribePrompt,
            _: CancelFlag,
        ) -> DescribeFuture {
            panic!("must use describe_batch")
        }
        fn describe_batch(
            &self,
            images: Vec<image::DynamicImage>,
            _: &DescribePrompt,
            _: CancelFlag,
        ) -> DescribeBatchFuture {
            let replies = (0..images.len())
                .map(|i| Ok(reply(&[("description", json!(format!("woman_1 img {i}")))])))
                .collect();
            Box::pin(async move { Ok(replies) })
        }
        fn condenses(&self) -> bool {
            true
        }
        fn condense_batch(&self, _: Vec<CondenseBatchInput>, _: CancelFlag) -> CondenseBatchFuture {
            Box::pin(async { Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned())) })
        }
    }

    let (url4, api4) = spawn_stub_api().await;
    let stage4 = stage(url4);
    let good4 = stage4.dataset_root.join("images/item_1.png");
    let bad4 = stage4.dataset_root.join("images/broken4.png");
    std::fs::write(&bad4, b"bad").unwrap();
    let mut payload4 = fit_payload(&stage4, fit_entry(1024));
    payload4["items"] = Value::Array(
        (0..3)
            .map(|i| {
                let path = if i == 1 { &bad4 } else { &good4 };
                json!({
                    "itemId": format!("mix_{i}"),
                    "imagePath": path.display().to_string(),
                    "relativePath": format!("images/mix_{i}.png"),
                    "assetId": Value::Null,
                })
            })
            .collect(),
    );
    let err4 = run_fit_job(&stage4, payload4, &CancelDuringCondenseDescriber, None)
        .await
        .expect_err("canceled during batch condense");
    assert!(matches!(err4, WorkerError::Canceled(_)), "{err4:?}");
    let canceled4 = terminal(&api4, "canceled");
    assert_eq!(canceled4["result"]["processedCount"], 3);
    assert_eq!(canceled4["result"]["describedCount"], 2);
    assert_eq!(canceled4["result"]["failedCount"], 1);
    assert_eq!(stored_items(&api4).len(), 3);
}

/// A portrait photo can be stored landscape: sideways with EXIF orientation 6, or centred on a wide
/// transparent canvas. Both describe paths must hand the describer the photo as it is seen and record
/// that size, which the prompt batch turns into the image's `[W:H]` line.
#[tokio::test]
async fn a_rotated_or_padded_photo_is_described_and_sized_as_seen() {
    use image::ImageEncoder;

    struct SizeDescriber {
        chunk: usize,
        seen: Mutex<Vec<(u32, u32)>>,
    }

    impl BatchDescriber for SizeDescriber {
        fn batch_chunk_size(&self) -> usize {
            self.chunk
        }

        fn describe(
            &self,
            image: image::DynamicImage,
            _: &DescribePrompt,
            _: CancelFlag,
        ) -> DescribeFuture {
            self.seen
                .lock()
                .unwrap()
                .push((image.width(), image.height()));
            Box::pin(async { Ok(Ok(reply(&[("description", json!("a tall scene"))]))) })
        }

        fn describe_batch(
            &self,
            images: Vec<image::DynamicImage>,
            _: &DescribePrompt,
            _: CancelFlag,
        ) -> DescribeBatchFuture {
            let mut seen = self.seen.lock().unwrap();
            let replies = images
                .iter()
                .map(|image| {
                    seen.push((image.width(), image.height()));
                    Ok(reply(&[("description", json!("a tall scene"))]))
                })
                .collect();
            Box::pin(async move { Ok(replies) })
        }
    }

    // Little-endian TIFF header and one IFD entry: Orientation (0x0112), SHORT, count 1, value 6.
    let exif = b"II\x2a\x00\x08\x00\x00\x00\x01\x00\x12\x01\x03\x00\x01\x00\x00\x00\x06\x00\x00\x00\x00\x00\x00\x00";
    let mut bytes = Vec::new();
    let mut encoder = image::codecs::png::PngEncoder::new(&mut bytes);
    encoder.set_exif_metadata(exif.to_vec()).expect("exif");
    let stored = image::RgbImage::from_pixel(21, 9, image::Rgb([12, 34, 56]));
    encoder
        .write_image(stored.as_raw(), 21, 9, image::ExtendedColorType::Rgb8)
        .expect("encode the rotated fixture");
    let padded = image::RgbaImage::from_fn(21, 9, |x, _| {
        image::Rgba([0, 0, 0, if (8..13).contains(&x) { 255 } else { 0 }])
    });
    let mut padded_bytes = std::io::Cursor::new(Vec::new());
    padded
        .write_to(&mut padded_bytes, image::ImageFormat::Png)
        .expect("encode the padded fixture");

    for (bytes, (width, height), chunk) in [
        (&bytes, (9, 21), 1),
        (&bytes, (9, 21), TEST_BATCH_DESCRIBE_CHUNK_SIZE),
        (padded_bytes.get_ref(), (5, 9), 1),
        (
            padded_bytes.get_ref(),
            (5, 9),
            TEST_BATCH_DESCRIBE_CHUNK_SIZE,
        ),
    ] {
        let (url, api) = spawn_stub_api().await;
        let stage = stage(url);
        let path = stage.dataset_root.join("images/photo.png");
        std::fs::write(&path, bytes).expect("write the fixture");
        let mut job_payload = payload(&stage, None);
        job_payload["items"] = (0..2)
            .map(|i| {
                json!({
                    "itemId": format!("photo_{i}"),
                    "imagePath": path.display().to_string(),
                    "relativePath": "images/photo.png",
                    "assetId": Value::Null,
                })
            })
            .collect();
        let describer = SizeDescriber {
            chunk,
            seen: Mutex::new(Vec::new()),
        };
        run_job(&stage, job_payload, &describer)
            .await
            .expect("the photos are described");

        assert_eq!(*describer.seen.lock().unwrap(), vec![(width, height); 2]);
        let items = stored_items(&api);
        assert_eq!(items.len(), 2);
        for item in items {
            assert_eq!(
                (item["width"].clone(), item["height"].clone()),
                (json!(width), json!(height)),
                "chunk size {chunk}"
            );
        }
    }
}

#[tokio::test]
async fn chunked_batch_describe_caps_high_resolution_images_before_retaining_chunk() {
    struct SizeInspectingBatchDescriber {
        observed_sizes: Mutex<Vec<(u32, u32)>>,
    }

    impl BatchDescriber for SizeInspectingBatchDescriber {
        fn batch_chunk_size(&self) -> usize {
            TEST_BATCH_DESCRIBE_CHUNK_SIZE
        }

        fn describe(
            &self,
            _: image::DynamicImage,
            _: &DescribePrompt,
            _: CancelFlag,
        ) -> DescribeFuture {
            panic!("multi-image high-res test must use describe_batch")
        }

        fn describe_batch(
            &self,
            images: Vec<image::DynamicImage>,
            _: &DescribePrompt,
            _: CancelFlag,
        ) -> DescribeBatchFuture {
            let mut sizes = self.observed_sizes.lock().unwrap();
            let mut replies = Vec::with_capacity(images.len());
            for img in images {
                sizes.push((img.width(), img.height()));
                replies.push(Ok(reply(&[("description", json!("high-res scene"))])));
            }
            Box::pin(async move { Ok(replies) })
        }
    }

    let (url, api) = spawn_stub_api().await;
    let stage_dir = stage(url);
    let hires_path = stage_dir.dataset_root.join("images/hires.png");
    let hires = image::RgbImage::from_pixel(2048, 1024, image::Rgb([12, 34, 56]));
    hires.save(&hires_path).expect("save 2048x1024 fixture");

    let mut job_payload = payload(&stage_dir, None);
    job_payload["items"] = Value::Array(
        (0..4)
            .map(|i| {
                json!({
                    "itemId": format!("hires_{i}"),
                    "imagePath": hires_path.display().to_string(),
                    "relativePath": format!("images/hires_{i}.png"),
                    "assetId": Value::Null,
                })
            })
            .collect(),
    );

    let describer = SizeInspectingBatchDescriber {
        observed_sizes: Mutex::new(Vec::new()),
    };
    run_job(&stage_dir, job_payload, &describer)
        .await
        .expect("high-res batch completes");

    // Inputs handed to describe_batch are already downscaled within the 1,048,576-pixel budget.
    let observed = describer.observed_sizes.lock().unwrap().clone();
    assert_eq!(observed.len(), 4);
    for (w, h) in observed {
        assert!(
            u64::from(w) * u64::from(h) <= 1_048_576,
            "retained chunk image {w}x{h} exceeded pixel budget"
        );
        assert!(
            w < 2048 && h < 1024,
            "expected downscaled dimensions, got {w}x{h}"
        );
    }

    // Stored dataset items preserve the exact original 2048x1024 dimensions.
    let items = stored_items(&api);
    assert_eq!(items.len(), 4);
    for item in items {
        assert_eq!(item["width"], 2048);
        assert_eq!(item["height"], 1024);
    }
}

/// SW-7403: the describer's decode schema names exactly the fields the parser reads, in the
/// contract's order (pose last), and each pose entry names exactly `label` and the pose slots.
#[test]
fn describer_reply_schema_names_exactly_the_parsed_fields() {
    let schema = describer_reply_schema();
    let names = |schema: &Value| -> Vec<String> {
        schema["properties"]
            .as_object()
            .expect("an object schema")
            .keys()
            .cloned()
            .collect()
    };
    let fields = names(&schema);
    let mut sorted_fields = fields.clone();
    sorted_fields.sort();
    let mut parsed: Vec<String> = DESCRIBE_FIELDS
        .iter()
        .map(|&name| name.to_owned())
        .collect();
    parsed.sort();
    assert_eq!(sorted_fields, parsed);
    // The constrained decode fixes key order: the [OUTPUT] contract's template order.
    let (prompt, _) = DescribePrompt::for_instruction(DescribeModel::VisionCaptioner, None);
    let contract = &prompt.output_contract;
    let template = &contract[contract.find('{').unwrap()..=contract.rfind('}').unwrap()];
    assert_eq!(
        crate::prompt_refine_jobs::tests::schema_keys(&schema),
        crate::prompt_refine_jobs::tests::template_keys(template),
        "the [OUTPUT] contract's order"
    );
    let entry = names(&schema["properties"]["pose"]["items"]);
    let slots: Vec<String> = std::iter::once("label")
        .chain(POSE_SLOTS.iter().map(|(slot, _)| *slot))
        .map(str::to_owned)
        .collect();
    assert_eq!(entry, slots);
    // The parser treats every field and slot as optional and ignores unknown keys.
    assert_eq!(schema["required"], json!([]));
    assert_eq!(schema["properties"]["pose"]["items"]["required"], json!([]));
    assert_eq!(schema["additionalProperties"], json!(false));
    assert_eq!(
        schema["properties"]["pose"]["items"]["additionalProperties"],
        json!(false)
    );
}

/// SW-7403: the describer schema compiles at the pinned inference revision, accepts the reply the
/// contract asks for (indented, pose entries per person) and an excluded empty field, and refuses
/// the key the plain JSON grammar let Qwen4 open with a `", "` token.
#[test]
fn describer_reply_schema_accepts_the_contract_reply_and_refuses_a_stray_key() {
    let schema = gen_core::core_llm::JsonSchema::compile(&describer_reply_schema())
        .expect("the describer schema compiles");
    let reply = r#"{
  "description": "A woman, woman_1, sits at a desk and smiles at a dog.",
  "style": "",
  "camera": "Medium shot at eye level, background softly blurred.",
  "composition": "woman_1 frame-left, the dog frame-right.",
  "lighting": "Soft window light from frame-left.",
  "environment": "A small office with a wooden desk.",
  "pose": [
    {
      "label": "woman_1",
      "body_line": "upright, hips on the chair",
      "stance": "seated; both feet on the floor",
      "facing": "chest toward the camera",
      "torso": "slight forward lean",
      "head": "turned toward frame-right",
      "left_arm": "forearm resting on the desk",
      "right_arm": "hidden",
      "left_leg": "knee bent ninety degrees",
      "right_leg": "knee bent ninety degrees",
      "depth": "desk in front of her waist",
      "placement": "frame-left, behind the desk"
    },
    {
      "label": "",
      "stance": "dog lying on the floor"
    }
  ]
}"#;
    assert!(schema.accepts(reply));
    let fields = parse_described_fields(reply).expect("the parser reads the reply");
    assert!(fields.fields[1].starts_with("woman_1 — Body line: upright"));
    assert!(schema.accepts(r#"{"description":"An empty room.","pose":[]}"#));
    for stray in [
        r#"{"description": "A room", "mood": "calm"}"#,
        r#"{"description": "A room", "": ""}"#,
        r#"{"description": "A room", ", \"style\": \"photo": ""}"#,
        r#"{"description": "A room", "description": "again"}"#,
        r#"{"pose": [{"label": "man_1", "hands": "on hips"}]}"#,
    ] {
        assert!(!schema.accepts(stray), "{stray}");
    }
}

/// SW-7403: a Thorough describe decodes with reasoning and so without the reply schema; its
/// text-only content edit of the JSON draft takes the describer schema back, never plain JSON.
#[test]
fn thorough_content_edit_carries_the_describer_reply_schema() {
    use gen_core::core_llm::{
        Constraint, ImageRef, KvCompressionPolicy, TextLlmOutput, ThinkingMode,
    };
    use sceneworks_core::options::prompt_content::PromptExclusion;

    let mut request = describe_request(
        None,
        "system".to_owned(),
        "user".to_owned(),
        ImageRef::new(1, 1, vec![0; 3]).unwrap(),
        &describer_capabilities(true),
        DescribeReviewMode::Thorough,
        CancelFlag::new(),
        KvCompressionPolicy::default(),
    );
    assert_eq!(request.thinking, ThinkingMode::Enabled);
    assert_eq!(request.constraint, None);
    let mut seen = Vec::new();
    crate::prompt_content_guard::generate_checked(
        &mut request,
        &[PromptExclusion::Style],
        "fixture",
        false,
        Some(&describer_reply_constraint()),
        |request| {
            seen.push((request.thinking, request.constraint.clone()));
            Ok(TextLlmOutput {
                text: if seen.len() == 1 {
                    r#"{"description":"A room.","style":"oil painting","pose":[]}"#
                } else {
                    r#"{"description":"A room.","style":"","pose":[]}"#
                }
                .to_owned(),
                ..Default::default()
            })
        },
    )
    .unwrap();
    assert_eq!(seen.len(), 2, "one reasoning describe, one content edit");
    assert_eq!(seen[0], (ThinkingMode::Enabled, None));
    let (thinking, constraint) = &seen[1];
    assert_eq!(*thinking, ThinkingMode::Disabled);
    let Some(Constraint::JsonSchema(schema)) = constraint else {
        panic!("the content edit decodes under {constraint:?}");
    };
    // The guard keeps the fields the draft wrote, each with the describer schema's own shape.
    let full = describer_reply_schema();
    let properties = schema.source()["properties"]
        .as_object()
        .expect("an object schema");
    assert_eq!(
        properties.keys().map(String::as_str).collect::<Vec<_>>(),
        ["description", "style", "pose"]
    );
    for (name, field) in properties {
        assert_eq!(field, &full["properties"][name], "{name}");
    }
    assert_eq!(schema.source()["additionalProperties"], json!(false));
}

/// Runs one describe draft through the content guard with a Style exclusion and returns the
/// constraint the content edit decoded under and the edit's reply. The edit replies with the draft
/// and its `style` emptied.
fn content_edit_of(
    review_mode: DescribeReviewMode,
    draft: Value,
) -> (Option<gen_core::core_llm::Constraint>, String) {
    use gen_core::core_llm::{ImageRef, KvCompressionPolicy, TextLlmOutput};
    use sceneworks_core::options::prompt_content::PromptExclusion;

    let mut request = describe_request(
        None,
        "system".to_owned(),
        "user".to_owned(),
        ImageRef::new(1, 1, vec![0; 3]).unwrap(),
        &describer_capabilities(true),
        review_mode,
        CancelFlag::new(),
        KvCompressionPolicy::default(),
    );
    let mut edited = draft.clone();
    edited["style"] = json!("");
    let mut constraints = Vec::new();
    let output = crate::prompt_content_guard::generate_checked(
        &mut request,
        &[PromptExclusion::Style],
        "fixture",
        false,
        Some(&describer_reply_constraint()),
        |request| {
            constraints.push(request.constraint.clone());
            let reply = if constraints.len() == 1 {
                &draft
            } else {
                &edited
            };
            Ok(TextLlmOutput {
                text: reply.to_string(),
                ..Default::default()
            })
        },
    )
    .unwrap();
    assert_eq!(constraints.len(), 2, "one describe, one content edit");
    (constraints.pop().unwrap(), output.text)
}

/// SW-7403: the parser reads a `pose` written as text or as a map keyed by label, which the
/// describer schema (a list of entries) refuses. The content edit of such a Thorough draft decodes
/// under plain JSON, so the pose keeps its shape and its text.
#[test]
fn a_thorough_draft_pose_the_schema_refuses_is_edited_under_plain_json() {
    use gen_core::core_llm::Constraint;

    let pose_index = DESCRIBE_FIELDS
        .iter()
        .position(|&name| name == "pose")
        .unwrap();
    for pose in [
        json!("She stands with her weight on the left leg."),
        json!({"woman_1": {"stance": "weight on the left leg", "head": "tilted down"}}),
    ] {
        let draft = json!({"description": "A room.", "style": "oil painting", "pose": pose});
        let (constraint, reply) = content_edit_of(DescribeReviewMode::Thorough, draft);
        assert_eq!(constraint, Some(Constraint::Json), "{pose}");
        let fields = parse_described_fields(&reply).unwrap();
        assert_eq!(
            fields.fields[pose_index],
            flatten_pose(&pose).unwrap(),
            "{pose}"
        );
        assert!(!fields.fields[pose_index].is_empty(), "{pose}");
    }
}

/// SW-7403: a Fast describe decodes under the full reply schema; its content edit narrows that
/// schema to the fields the draft wrote, each required, so the edit can neither add a field nor
/// drop one.
#[test]
fn a_fast_content_edit_narrows_the_schema_to_the_drafts_fields() {
    use gen_core::core_llm::Constraint;

    let draft = json!({"description": "A room.", "style": "oil painting"});
    let (constraint, _) = content_edit_of(DescribeReviewMode::Fast, draft);
    let Some(Constraint::JsonSchema(schema)) = constraint else {
        panic!("the content edit decodes under {constraint:?}");
    };
    let full = describer_reply_schema();
    let properties = schema.source()["properties"].as_object().unwrap();
    assert_eq!(
        properties.keys().map(String::as_str).collect::<Vec<_>>(),
        ["description", "style"]
    );
    for (name, field) in properties {
        assert_eq!(field, &full["properties"][name], "{name}");
    }
    assert_eq!(schema.source()["required"], json!(["description", "style"]));
    assert!(schema.accepts(r#"{"description":"A room.","style":""}"#));
    assert!(!schema.accepts(r#"{"description":"A room."}"#));
    assert!(!schema.accepts(r#"{"description":"A room.","style":"","pose":[]}"#));
}

/// A job of `job_type` whose payload is `payload` plus the describer's shipped catalog entry.
fn describer_job(job_type: &str, describer: &TieredDescriber, payload: Value) -> JobSnapshot {
    let mut payload = payload;
    payload["modelManifestEntries"] =
        json!([crate::test_env::shipped_catalog_entry(describer.model_id)]);
    serde_json::from_value(json!({
        "id": "job_fit", "type": job_type, "status": "running", "payload": payload,
        "result": {}, "requestedGpu": "auto", "workerId": "w", "progress": 0,
        "stage": "running", "message": "", "attempts": 1, "cancelRequested": false,
        "createdAt": "2026-12-05T00:00:00Z", "updatedAt": "2026-12-05T00:00:00Z"
    }))
    .unwrap()
}

/// The fit check before the source guard reads the same tier the batch handler checks, from the
/// payload alone, and only for jobs whose handler checks one.
#[test]
fn the_fit_check_before_verification_reads_the_tier_its_handler_checks() {
    use sceneworks_core::dataset_batch_describe::TIERED_DESCRIBERS;
    let stage = bare_stage();
    for describer in TIERED_DESCRIBERS {
        for requested in describer
            .tiers
            .iter()
            .map(|tier| json!(tier))
            .chain([Value::Null])
        {
            let mut payload = payload(&stage, None);
            payload["model"] = json!(describer.repo);
            payload["variant"] = requested.clone();
            let parsed =
                parse_batch_describe_request(&stage.settings, payload.as_object().unwrap())
                    .unwrap();
            let DescribeModel::Tiered(handled) = parsed.model else {
                panic!("{} is not tiered", describer.repo)
            };
            let expected =
                EarlyFitCheck::Tiered(handled, parsed.tier.unwrap_or(handled.default_tier));
            assert_eq!(
                early_fit_check(&JobType::DatasetBatchDescribe, payload.as_object().unwrap()),
                Some(expected),
                "{} {requested}",
                describer.model_id
            );
        }
        let measure = json!({"model": describer.repo, "measureOnly": true});
        assert_eq!(
            early_fit_check(&JobType::DatasetBatchDescribe, measure.as_object().unwrap()),
            None
        );
        let unreadable = json!({"model": describer.repo, "variant": 4});
        assert_eq!(
            early_fit_check(
                &JobType::DatasetBatchDescribe,
                unreadable.as_object().unwrap()
            ),
            None
        );
    }
    let captioner = json!({"model": VISION_CAPTIONER_REPO});
    assert_eq!(
        early_fit_check(
            &JobType::DatasetBatchDescribe,
            captioner.as_object().unwrap()
        ),
        None
    );
    let qwen4 = json!({"model": QWEN4_35B_A3B_DESCRIBER.repo, "variant": "q4"});
    assert_eq!(
        early_fit_check(&JobType::ImageGenerate, qwen4.as_object().unwrap()),
        None
    );
    // Loop: the tier its handler resolves (`crate::loop_utility::job_tier`) on each of its three
    // entry points, and nothing for a job that loads no Loop weights.
    use sceneworks_core::loop_utility;
    let check = |job_type: JobType, payload: Value| {
        early_fit_check(&job_type, payload.as_object().unwrap())
    };
    // Loop has no default tier: a job naming none is refused by its handler, never checked here.
    for (requested, expected) in loop_utility::TIERS
        .iter()
        .map(|tier| (json!(tier), Some(EarlyFitCheck::Loop(tier))))
        .chain([(Value::Null, None)])
    {
        assert_eq!(
            check(
                JobType::DatasetBatchDescribe,
                json!({"model": loop_utility::MODEL_REPO, "variant": requested})
            ),
            expected
        );
        assert_eq!(
            check(
                JobType::PromptRefine,
                json!({"task": "image_describe", "model": loop_utility::MODEL_REPO,
                    "variant": requested, "imagePath": "a.png"})
            ),
            expected
        );
        assert_eq!(
            check(
                JobType::TrainingCaption,
                json!({"captioner": loop_utility::CAPTIONER,
                    "modelNameOrPath": loop_utility::MODEL_REPO, "variant": requested})
            ),
            expected
        );
    }
    assert_eq!(
        check(
            JobType::DatasetBatchDescribe,
            json!({"model": loop_utility::MODEL_REPO, "measureOnly": true})
        ),
        None
    );
    assert_eq!(
        check(
            JobType::TrainingCaption,
            json!({"captioner": loop_utility::CAPTIONER,
                "modelNameOrPath": loop_utility::MODEL_REPO, "mode": "triggerOnly"})
        ),
        None,
        "a trigger-only caption loads nothing"
    );
    assert_eq!(
        check(
            JobType::TrainingCaption,
            json!({"captioner": "joy_caption", "modelNameOrPath": loop_utility::MODEL_REPO})
        ),
        None
    );
    assert_eq!(
        check(
            JobType::PromptRefine,
            json!({"task": "image_describe", "imagePath": "a.png"})
        ),
        None,
        "the default refiner is not Loop"
    );
}

/// The describer jobs the dispatcher checks before its source guard, each with a payload the
/// guard refuses the moment it runs (an explicit-download operation on a job that is not a
/// download): a tiered describer's batch and both "Prompt from image" tasks, and Loop's batch,
/// prompt refinement and training caption. `(job, refusal the check makes)` per tier.
fn guarded_describer_jobs() -> Vec<(JobSnapshot, String)> {
    use sceneworks_core::dataset_batch_describe::{GEMMA4_26B_A4B_DESCRIBER, GEMMA4_31B_DESCRIBER};
    use sceneworks_core::loop_utility;
    let tripwire = json!({"kind": "explicit_download"});
    let mut jobs = Vec::new();
    for describer in [
        &QWEN4_35B_A3B_DESCRIBER,
        &GEMMA4_31B_DESCRIBER,
        &GEMMA4_26B_A4B_DESCRIBER,
    ] {
        for tier in describer.tiers {
            let refusal = format!("The {tier} tier of the {} needs ", describer.display_name());
            for (job_type, payload) in [
                (
                    "dataset_batch_describe",
                    json!({"model": describer.repo, "variant": tier}),
                ),
                (
                    "prompt_refine",
                    json!({"task": "image_describe", "model": describer.repo, "variant": tier,
                        "imagePath": "absent.png"}),
                ),
                (
                    "prompt_refine",
                    json!({"task": "image_caption", "model": describer.repo, "variant": tier,
                        "imagePath": "absent.png"}),
                ),
            ] {
                let mut job = describer_job(job_type, describer, payload);
                job.payload
                    .insert("modelArtifactOperation".to_owned(), tripwire.clone());
                jobs.push((job, refusal.clone()));
            }
        }
    }
    let loop_entry = crate::test_env::shipped_catalog_entry(loop_utility::MODEL_ID);
    let entry = json!([loop_entry]);
    for tier in loop_utility::TIERS {
        let refusal = format!("{} {tier} needs ", loop_utility::MODEL_NAME);
        for (job_type, payload) in [
            (
                "dataset_batch_describe",
                json!({"model": loop_utility::MODEL_REPO, "variant": tier}),
            ),
            (
                "prompt_refine",
                json!({"task": "image_describe", "model": loop_utility::MODEL_REPO,
                    "variant": tier, "imagePath": "absent.png"}),
            ),
            (
                "training_caption",
                json!({"captioner": loop_utility::CAPTIONER,
                    "modelNameOrPath": loop_utility::MODEL_REPO, "variant": tier}),
            ),
        ] {
            let mut job = describer_job(job_type, &QWEN4_35B_A3B_DESCRIBER, payload);
            job.payload
                .insert("modelManifestEntries".to_owned(), entry.clone());
            job.payload
                .insert("modelArtifactOperation".to_owned(), tripwire.clone());
            jobs.push((job, refusal.clone()));
        }
    }
    jobs
}

/// Run `job` through the real utility dispatcher against a stub API; the failed post's message
/// and error.
fn dispatch_to_failure(settings: &Settings, job: JobSnapshot) -> String {
    let settings = settings.clone();
    // The full utility dispatcher embeds every handler future; give it a big stack, as the other
    // dispatcher-level tests do.
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async move {
                    const STAMP: &str = "2026-12-05T00:00:00Z";
                    let job_type = serde_json::to_value(&job.job_type).unwrap();
                    let (url, posts) = crate::test_api_stub::smoke_api(
                        crate::test_api_stub::smoke_job(
                            &job.id,
                            job_type.as_str().unwrap(),
                            None,
                            None,
                            "w",
                            STAMP,
                        ),
                        crate::test_api_stub::smoke_worker("w", &job.id, STAMP),
                        None,
                    )
                    .await;
                    let mut settings = settings;
                    settings.api_url = url;
                    let api = crate::ApiClient::new(&settings);
                    crate::utility_dispatch::run_utility_job(
                        &api,
                        &settings,
                        &reqwest::Client::new(),
                        job,
                        None,
                        gen_core::CancelFlag::new(),
                    )
                    .await;
                    let posts = posts.lock().unwrap();
                    let failed = posts
                        .iter()
                        .find(|(_, body)| body["status"] == "failed")
                        .map(|(_, body)| format!("{} {}", body["message"], body["error"]))
                        .unwrap_or_else(|| panic!("the job did not fail: {posts:?}"));
                    failed
                })
        })
        .unwrap()
        .join()
        .unwrap()
}

/// SW-F394 (E7, E11): through the real utility dispatcher, on a worker capped below every floor, a
/// Qwen4 batch describe and both "Prompt from image" tasks, and Loop's batch describe, prompt
/// refinement and training caption, all fail with their handler's memory refusal: the source
/// guard, which would have refused each payload the moment it ran, never ran. Uncapped, the same
/// jobs pass the check and reach the guard, which refuses them: the check refuses only what
/// cannot fit.
#[test]
fn an_unfit_describer_tier_is_refused_before_the_source_guard_runs() {
    #[cfg(target_os = "macos")]
    let cap_env = crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV;
    #[cfg(not(target_os = "macos"))]
    let cap_env = crate::vram_gate::CUDA_VRAM_CAP_ENV;
    const GUARD: &str = "explicit-download artifact operation is invalid";
    let temp = tempfile::tempdir().unwrap();
    let data = temp.path().to_path_buf();
    let _cache =
        sceneworks_core::hf_home::test_support::CacheRootGuard::new(data.clone(), data.join("hub"));
    let mut settings = crate::test_env::offline_settings();
    settings.data_dir = data;
    {
        let _cap = crate::test_env::EnvVars::set(&[(cap_env, "4")]);
        for (job, refusal) in guarded_describer_jobs() {
            let case = format!("{:?} {}", job.job_type, job.payload["variant"]);
            let failed = dispatch_to_failure(&settings, job);
            assert!(
                failed.contains(&refusal)
                    && failed.contains("but this worker has 4.0 GB")
                    && !failed.contains(GUARD),
                "{case}: {failed}"
            );
        }
    }
    {
        let _cap = crate::test_env::EnvVars::set(&[(cap_env, "4096")]);
        for (job, _) in guarded_describer_jobs() {
            let case = format!("{:?} {}", job.job_type, job.payload["variant"]);
            let failed = dispatch_to_failure(&settings, job);
            assert!(failed.contains(GUARD), "{case}: {failed}");
        }
    }
}

/// SW-7421 (MMA-5 / AC2, D4, E5, E6): a Qwen3.8-27B describe job with the live budget at its
/// minimum is admitted with the optimized composition stamped (`memoryStrategy.rung ==
/// "bounded_attention"`, `selectedFeatureId == "llm_optimized_composition"`, `allow_block_draft ==
/// false`, `kv_compression == Qualified`), with zero model weights required.
#[test]
fn ac2_qwen38_describe_at_minimum_is_admitted_with_optimized_composition_stamped() {
    use sceneworks_core::admission::{EvidenceBasis, MEMORY_STRATEGY_KEY};
    use sceneworks_core::memory_anchor::{
        AnchorBackend, AnchorRole, LlmVlmAnchor, LlmVlmAnchorGeometry, LlmVlmArchitectureFacts,
    };

    const GIB: u64 = 1024 * 1024 * 1024;
    let store = sceneworks_core::memory_anchor::packaged_memory_anchors();

    for (backend, floor_gb) in [("mlx", 27.0f64), ("candle", 21.0f64)] {
        let payload = json!({
            "model": QWEN38_27B_DESCRIBER_REPO,
            "variant": "q4",
        })
        .as_object()
        .cloned()
        .unwrap();

        // 1. Budget EXACTLY at minimum -> admitted with optimized composition stamped (AC2).
        let admitted = admit_tiered_describer_plan(
            &JobType::DatasetBatchDescribe,
            &payload,
            backend,
            &QWEN38_27B_DESCRIBER,
            "q4",
            Some(floor_gb),
            Some(floor_gb),
            store,
        )
        .expect("Qwen3.8-27B at its exact minimum must be admitted");
        assert!(admitted.warning.is_none());
        assert!(admitted.composition.optimized);
        assert!(
            !admitted.composition.allow_block_draft,
            "optimized composition must drop optional speculative block draft at minimum (E11)"
        );
        assert_eq!(
            admitted.composition.kv_compression,
            gen_core::core_llm::KvCompressionPolicy::Qualified
        );
        assert_eq!(admitted.plan.rung_key(), "bounded_attention");
        assert_eq!(
            admitted.plan.selected_feature_id.as_deref(),
            Some(crate::admission::utility::LLM_OPTIMIZED_COMPOSITION_FEATURE_ID)
        );
        assert_eq!(admitted.plan.minimum_bytes, Some((floor_gb as u64) * GIB));
        assert_eq!(admitted.plan.minimum_basis, Some(EvidenceBasis::Floor));

        // Stamp via the single canonical writer (`with_decode_record` -> `stamp_memory_decision`).
        let describer = VisionCaptionerDescriber::new(
            DescribeModel::Tiered(&QWEN38_27B_DESCRIBER),
            PathBuf::from("q4-full"),
            "job-ac2".to_owned(),
        )
        .with_kv_compression(admitted.composition.kv_compression)
        .with_admitted_plan(Some(admitted.plan.clone()));
        let mut stamped = JsonObject::new();
        stamped = with_decode_record(stamped, &describer);
        let strategy = stamped
            .get(MEMORY_STRATEGY_KEY)
            .and_then(Value::as_object)
            .expect("memoryStrategy must be stamped on describe result");
        assert_eq!(strategy["rung"], json!("bounded_attention"));
        assert_eq!(
            strategy["selectedFeatureId"],
            json!(crate::admission::utility::LLM_OPTIMIZED_COMPOSITION_FEATURE_ID)
        );
        assert_eq!(strategy["minimumBytes"], json!((floor_gb as u64) * GIB));
        assert_eq!(strategy["minimumBasis"], json!("floor"));

        // 2. Ample headroom above minimum -> resident composition keeps speculative block draft.
        let ample = admit_tiered_describer_plan(
            &JobType::DatasetBatchDescribe,
            &payload,
            backend,
            &QWEN38_27B_DESCRIBER,
            "q4",
            Some(floor_gb),
            Some(floor_gb + 4.0),
            store,
        )
        .expect("Qwen3.8-27B with ample headroom must be admitted");
        assert!(!ample.composition.optimized);
        assert!(ample.composition.allow_block_draft);
        assert_eq!(ample.plan.rung_key(), "resident");
        assert_eq!(
            ample.plan.selected_feature_id.as_deref(),
            Some(crate::admission::utility::LLM_RESIDENT_COMPOSITION_FEATURE_ID)
        );

        // 3. D4 + reserve-rule alignment: when a measured optimized anchor (`BackendDefault`
        //    reserve) has a lower minimum than the legacy floor:
        //    - `measured_gib + reserve_gb` yields `live_budget_bytes == measured_gib * GIB` and is
        //      NEVER refused by the higher legacy floor, selecting `llm_optimized_composition`.
        //    - below `measured_gib + reserve_gb` (e.g. raw `measured_gib` without reserve),
        //      subtracting the backend reserve puts `live_budget_bytes < measured_gib * GIB`,
        //      aligning with API submit & worker pre-guard and refusing via the legacy floor rule.
        let mut anchored_store = store.expect("packaged store").clone();
        let measured_gib = (floor_gb as u64) - 3;
        let reserve_gb = if backend == "mlx" {
            crate::admission::budget::bytes_to_gib(
                crate::admission::budget::mlx_unified_reserve_bytes(floor_gb),
            )
        } else {
            crate::admission::budget::bytes_to_gib(
                crate::admission::budget::candle_vram_reserve_bytes(),
            )
        };
        anchored_store.llm_vlm_anchors.push(LlmVlmAnchor {
            id: format!("vision_describe_qwen3_8_27b:{backend}:q4:optimized"),
            model_quant_id: Some(format!("vision_describe_qwen3_8_27b:{backend}:q4")),
            model_id: QWEN38_27B_DESCRIBER.model_id.to_owned(),
            backend: if backend == "mlx" {
                AnchorBackend::Mlx
            } else {
                AnchorBackend::Candle
            },
            tier: "q4".to_owned(),
            anchor_role: AnchorRole::Optimized,
            geometry: LlmVlmAnchorGeometry::new(512, 1024, 576, 1),
            architecture_facts: LlmVlmArchitectureFacts {
                num_layers: 64,
                num_kv_layers: Some(16),
                num_kv_heads: 4,
                head_dim: 128,
                kv_dtype_bytes: 2,
                hidden_size: Some(5120),
                vision_activation_bytes_per_token: None,
            },
            peak_bytes: measured_gib * GIB,
            weights_bytes: Some((measured_gib - 2) * GIB),
            kv_compression_engaged: true,
            speculative_draft_engaged: false,
            source_capture: None,
        });
        let d4_admitted = admit_tiered_describer_plan(
            &JobType::DatasetBatchDescribe,
            &payload,
            backend,
            &QWEN38_27B_DESCRIBER,
            "q4",
            Some(floor_gb),
            Some(measured_gib as f64 + reserve_gb),
            Some(&anchored_store),
        )
        .expect(
            "D4: measured_gib + reserve covers measured minimum and must admit even below legacy floor",
        );
        assert!(d4_admitted.warning.is_none());
        assert!(d4_admitted.composition.optimized);
        assert!(!d4_admitted.composition.allow_block_draft);
        assert_eq!(
            d4_admitted.plan.selected_feature_id.as_deref(),
            Some(crate::admission::utility::LLM_OPTIMIZED_COMPOSITION_FEATURE_ID)
        );
        assert_eq!(d4_admitted.plan.minimum_bytes, Some(measured_gib * GIB));
        assert_eq!(
            d4_admitted.plan.minimum_basis,
            Some(EvidenceBasis::Measured)
        );

        let below_reserve = admit_tiered_describer_plan(
            &JobType::DatasetBatchDescribe,
            &payload,
            backend,
            &QWEN38_27B_DESCRIBER,
            "q4",
            Some(floor_gb),
            Some(measured_gib as f64 + reserve_gb - 0.5),
            Some(&anchored_store),
        )
        .expect_err(
            "below measured_gib + reserve must fail reserve-adjusted minimum and refuse via legacy rule",
        );
        assert!(
            below_reserve
                .to_string()
                .contains(&QWEN38_27B_DESCRIBER.display_name()),
            "{below_reserve}"
        );
    }
}

/// SW-7428 (OPT-1) & SW-7432 (OPT-5): when a model quant has both resident and optimized anchors,
/// a budget between them selects the optimized composition (`LayerResidency::Sequential`,
/// `batch_chunk_size == 1`, block draft & shadow LM head dropped), while a budget covering the
/// resident anchor keeps `LayerResidency::Resident`, block draft + shadow LM head, and
/// `batch_chunk_size == BATCH_SPECULATIVE_CHUNK_SIZE`.
#[test]
fn opt1_and_opt5_select_layer_residency_and_batch_size_from_resident_vs_optimized_anchors() {
    use crate::block_draft::BlockDraftChoice;
    use gen_core::core_llm::{LayerResidency, Quantize, SpeculativeVerify};
    use sceneworks_core::memory_anchor::{
        AnchorBackend, AnchorRole, LlmVlmAnchor, LlmVlmAnchorGeometry, LlmVlmArchitectureFacts,
    };

    const GIB: u64 = 1024 * 1024 * 1024;
    let base_store =
        sceneworks_core::memory_anchor::packaged_memory_anchors().expect("packaged memory anchors");

    let bf16_draft = BlockDraftChoice {
        repo: "SceneWorks/qwen3.8-27b-dflash2".to_owned(),
        revision: "9030fabfb5e3ca0c5c180f84927af86aa9f9a2e9".to_owned(),
        dir: PathBuf::from("/hub/dflash2"),
        precision: "q8",
        lm_head_precision: Some("q8"),
        decided_for: "Mlx bf16".to_owned(),
        auto_keeps_mtp: None,
        verify: SpeculativeVerify::Linear,
    };

    for backend in ["mlx", "candle"] {
        let mut store = base_store.clone();
        let anchor_backend = if backend == "mlx" {
            AnchorBackend::Mlx
        } else {
            AnchorBackend::Candle
        };
        let facts = LlmVlmArchitectureFacts {
            num_layers: 64,
            num_kv_layers: Some(16),
            num_kv_heads: 4,
            head_dim: 128,
            kv_dtype_bytes: 2,
            hidden_size: Some(5120),
            vision_activation_bytes_per_token: None,
        };
        // Optimized anchor at 10 GiB (layer streaming + draft-free), resident anchor at 30 GiB.
        store.llm_vlm_anchors.push(LlmVlmAnchor {
            id: format!("vision_describe_qwen3_8_27b:{backend}:bf16:optimized"),
            model_quant_id: Some(format!("vision_describe_qwen3_8_27b:{backend}:bf16")),
            model_id: QWEN38_27B_DESCRIBER.model_id.to_owned(),
            backend: anchor_backend,
            tier: "bf16".to_owned(),
            anchor_role: AnchorRole::Optimized,
            geometry: LlmVlmAnchorGeometry::new(512, 1024, 576, 1),
            architecture_facts: facts,
            peak_bytes: 10 * GIB,
            weights_bytes: Some(8 * GIB),
            kv_compression_engaged: true,
            speculative_draft_engaged: false,
            source_capture: None,
        });
        store.llm_vlm_anchors.push(LlmVlmAnchor {
            id: format!("vision_describe_qwen3_8_27b:{backend}:bf16:resident"),
            model_quant_id: Some(format!("vision_describe_qwen3_8_27b:{backend}:bf16")),
            model_id: QWEN38_27B_DESCRIBER.model_id.to_owned(),
            backend: anchor_backend,
            tier: "bf16".to_owned(),
            anchor_role: AnchorRole::Resident,
            geometry: LlmVlmAnchorGeometry::new(512, 1024, 576, 1),
            architecture_facts: facts,
            peak_bytes: 30 * GIB,
            weights_bytes: Some(27 * GIB),
            kv_compression_engaged: false,
            speculative_draft_engaged: true,
            source_capture: None,
        });

        let payload = json!({
            "model": QWEN38_27B_DESCRIBER_REPO,
            "variant": "bf16",
        })
        .as_object()
        .cloned()
        .unwrap();

        let reserve_for = |avail_gb: f64| {
            if backend == "mlx" {
                crate::admission::budget::bytes_to_gib(
                    crate::admission::budget::mlx_unified_reserve_bytes(avail_gb),
                )
            } else {
                crate::admission::budget::bytes_to_gib(
                    crate::admission::budget::candle_vram_reserve_bytes(),
                )
            }
        };

        // 1. Tight budget between optimized (10 GiB) and resident (30 GiB) anchors ->
        //    optimized composition: Sequential layer residency, B = 1, draft & shadow head dropped.
        let between_avail = 20.0 + reserve_for(20.0);
        let tight = admit_tiered_describer_plan(
            &JobType::DatasetBatchDescribe,
            &payload,
            backend,
            &QWEN38_27B_DESCRIBER,
            "bf16",
            Some(56.0),
            Some(between_avail),
            Some(&store),
        )
        .expect(
            "budget between optimized and resident anchors must admit in optimized composition",
        );
        assert!(tight.composition.optimized);
        assert_eq!(
            tight.composition.layer_residency,
            LayerResidency::Sequential
        );
        assert!(!tight.composition.allow_block_draft);
        assert!(!tight.composition.allow_batched_speculation);

        let tight_describer = VisionCaptionerDescriber::new(
            DescribeModel::Tiered(&QWEN38_27B_DESCRIBER),
            PathBuf::from("/hub/qwen38-bf16"),
            "job-tight".to_owned(),
        )
        .with_block_draft(Some(bf16_draft.clone()))
        .with_composition(&tight.composition);
        assert_eq!(tight_describer.batch_chunk_size(), 1);
        let (tight_spec, _) = tight_describer.load_key();
        assert_eq!(tight_spec.layer_residency, LayerResidency::Sequential);
        assert_eq!(tight_spec.draft_source, None);
        assert_eq!(tight_spec.draft_quantize, None);
        assert_eq!(tight_spec.draft_lm_head_quantize, None);

        // 2. Budget covering the resident anchor (30 GiB) -> resident composition:
        //    Resident layer residency, B > 1 batched speculation, block draft & shadow LM head kept.
        let ample_avail = 36.0 + reserve_for(48.0);
        let resident = admit_tiered_describer_plan(
            &JobType::DatasetBatchDescribe,
            &payload,
            backend,
            &QWEN38_27B_DESCRIBER,
            "bf16",
            Some(56.0),
            Some(ample_avail),
            Some(&store),
        )
        .expect("budget covering resident anchor must admit in resident composition");
        assert!(!resident.composition.optimized);
        assert_eq!(
            resident.composition.layer_residency,
            LayerResidency::Resident
        );
        assert!(resident.composition.allow_block_draft);
        assert!(resident.composition.allow_batched_speculation);

        let resident_describer = VisionCaptionerDescriber::new(
            DescribeModel::Tiered(&QWEN38_27B_DESCRIBER),
            PathBuf::from("/hub/qwen38-bf16"),
            "job-resident".to_owned(),
        )
        .with_block_draft(Some(bf16_draft.clone()))
        .with_composition(&resident.composition);
        assert_eq!(
            resident_describer.batch_chunk_size(),
            BATCH_SPECULATIVE_CHUNK_SIZE
        );
        let (res_spec, _) = resident_describer.load_key();
        assert_eq!(res_spec.layer_residency, LayerResidency::Resident);
        assert_eq!(res_spec.draft_source.as_deref(), Some("/hub/dflash2"));
        assert_eq!(res_spec.draft_quantize, Some(Quantize::Q8));
        assert_eq!(res_spec.draft_lm_head_quantize, Some(Quantize::Q8));

        // Non-tiered describers stay sequential (`batch_chunk_size == 1`) even in resident mode.
        for non_tiered in [DescribeModel::VisionCaptioner, DescribeModel::Loop] {
            let desc = VisionCaptionerDescriber::new(
                non_tiered,
                PathBuf::from("/hub/other"),
                "job-other".to_owned(),
            )
            .with_composition(&resident.composition);
            assert_eq!(desc.batch_chunk_size(), 1, "{non_tiered:?} stays B=1");
        }
    }
}

/// SW-7432 (OPT-5): batched describe forwards `speculative` & `speculative_verify` options to
/// `generate_batch`, aggregates proposer counters in `DecodeTally` (`proposer`, `proposedTokens`,
/// `acceptedTokens`, `targetPasses`, `acceptedTokensPerPass`), and surfaces
/// `BATCH_SPECULATIVE_NOT_ADMITTED` fallbacks when the engine drops batched speculation for memory.
#[test]
fn opt5_batched_describe_forwards_speculation_aggregates_proposer_counters_and_surfaces_fallback() {
    use crate::block_draft::BlockDraftChoice;
    use gen_core::core_llm::{
        DecodeDraft, DecodeReport, DraftReport, FinishReason, LoadReport, ProposerKind,
        Speculative, SpeculativeVerify, StreamEvent, TextLlm, TextLlmCapabilities,
        TextLlmDescriptor, TextLlmOutput, TextLlmRequest, Usage, BATCH_SPECULATIVE_NOT_ADMITTED,
    };
    use std::sync::OnceLock;

    struct CapturingBatchTextLlm {
        seen_speculative: Mutex<Vec<(Option<Speculative>, SpeculativeVerify)>>,
        load_report: LoadReport,
        batch_outcomes: Mutex<VecDeque<Vec<gen_core::core_llm::Result<TextLlmOutput>>>>,
    }

    impl TextLlm for CapturingBatchTextLlm {
        fn descriptor(&self) -> &TextLlmDescriptor {
            static DESC: OnceLock<TextLlmDescriptor> = OnceLock::new();
            DESC.get_or_init(|| TextLlmDescriptor {
                id: "stub-batched-spec".to_owned(),
                family: "qwen3_5".to_owned(),
                backend: "stub".to_owned(),
                capabilities: TextLlmCapabilities::default(),
            })
        }

        fn load_report(&self) -> Option<LoadReport> {
            Some(self.load_report.clone())
        }

        fn validate(&self, _req: &TextLlmRequest) -> gen_core::core_llm::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _req: &TextLlmRequest,
            _on_event: &mut dyn FnMut(StreamEvent),
        ) -> gen_core::core_llm::Result<TextLlmOutput> {
            unreachable!("batched describe path should call generate_batch")
        }

        fn generate_batch(
            &self,
            reqs: &[TextLlmRequest],
            _on_event: &mut dyn FnMut(usize, StreamEvent),
        ) -> Vec<gen_core::core_llm::Result<TextLlmOutput>> {
            let mut seen = self.seen_speculative.lock().unwrap();
            for req in reqs {
                seen.push((req.speculative, req.speculative_verify));
            }
            self.batch_outcomes
                .lock()
                .unwrap()
                .pop_front()
                .expect("queued batch outcomes")
        }
    }

    let draft = BlockDraftChoice {
        repo: "SceneWorks/qwen3.8-27b-dflash2".to_owned(),
        revision: "9030fabfb5e3ca0c5c180f84927af86aa9f9a2e9".to_owned(),
        dir: PathBuf::from("/hub/dflash2"),
        precision: "q8",
        lm_head_precision: Some("q8"),
        decided_for: "Mlx bf16".to_owned(),
        auto_keeps_mtp: None,
        verify: SpeculativeVerify::Linear,
    };

    let spec_output = |desc: &str, verify_steps: u64, proposed: u64, accepted: u64| {
        Ok(TextLlmOutput {
            text: reply(&[("description", json!(desc))]),
            usage: Usage {
                prompt_tokens: 64,
                generated_tokens: accepted as u32,
            },
            finish_reason: Some(FinishReason::Stop),
            decode: Some(DecodeReport {
                path: "continuous".to_owned(),
                proposer: ProposerKind::BlockDraft,
                draft_tokens: Some(4),
                draft: Some(DecodeDraft {
                    source: "/hub/dflash2".to_owned(),
                    format: "dflash2".to_owned(),
                    precision: "q8".to_owned(),
                }),
                verify_steps,
                proposed_tokens: proposed,
                accepted_tokens: accepted,
                ..Default::default()
            }),
            ..Default::default()
        })
    };

    let fallback_output = |desc: &str, tokens: u64| {
        Ok(TextLlmOutput {
            text: reply(&[("description", json!(desc))]),
            usage: Usage {
                prompt_tokens: 64,
                generated_tokens: tokens as u32,
            },
            finish_reason: Some(FinishReason::Stop),
            decode: Some(DecodeReport {
                path: "continuous".to_owned(),
                proposer: ProposerKind::None,
                verify_steps: tokens,
                proposed_tokens: 0,
                accepted_tokens: tokens,
                fallbacks: vec![BATCH_SPECULATIVE_NOT_ADMITTED.to_owned()],
                ..Default::default()
            }),
            ..Default::default()
        })
    };

    let model = CapturingBatchTextLlm {
        seen_speculative: Mutex::new(Vec::new()),
        load_report: LoadReport {
            draft: Some(DraftReport::resident("/hub/dflash2")),
            ..Default::default()
        },
        batch_outcomes: Mutex::new(VecDeque::from([
            // Batch 1: speculative block_draft succeeds across B=2 images.
            vec![
                spec_output("coastal cliff at dawn", 6, 24, 18),
                spec_output("forest trail in fog", 4, 16, 12),
            ],
            // Batch 2: live memory pressure fires BATCH_SPECULATIVE_NOT_ADMITTED.
            vec![
                fallback_output("city skyline at dusk", 10),
                fallback_output("snowy ridge", 10),
            ],
        ])),
    };

    let image = gen_core::core_llm::ImageRef {
        width: 2,
        height: 2,
        pixels: vec![0; 2 * 2 * 3],
    };
    let make_batch_reqs = |allow_block_draft: bool| -> Vec<_> {
        (0..2)
            .map(|i| {
                describe_request_with_draft(
                    Some(Speculative::Auto),
                    Some(&draft),
                    allow_block_draft,
                    "sys".to_owned(),
                    format!("usr {i}"),
                    image.clone(),
                    &describer_capabilities(true),
                    DescribeReviewMode::Fast,
                    CancelFlag::new(),
                    Default::default(),
                )
            })
            .collect()
    };

    // 1. Batched speculative describe forwards Auto + measured verify layout and aggregates counters.
    let tally = crate::block_draft::SharedDecodeTally::default();
    let mut batch1 = make_batch_reqs(true);
    let results1 = run_vision_describe_batch_on_model(
        &model,
        "Qwen3.8 27B describer",
        "job-opt5",
        &mut batch1,
        &[],
        false,
        &tally,
        Some(&draft),
    )
    .expect("batched speculative describe succeeds");
    assert_eq!(results1.len(), 2);
    assert!(results1.iter().all(Result::is_ok));
    assert_eq!(
        *model.seen_speculative.lock().unwrap(),
        vec![
            (Some(Speculative::Auto), SpeculativeVerify::Linear),
            (Some(Speculative::Auto), SpeculativeVerify::Linear),
        ]
    );
    let rec1 = &tally.lock().unwrap().record()["describe"];
    assert_eq!(rec1["generations"], 2);
    assert_eq!(rec1["proposer"], "block_draft");
    assert_eq!(rec1["targetPasses"], 10);
    assert_eq!(rec1["proposedTokens"], 40);
    assert_eq!(rec1["acceptedTokens"], 30);
    assert_eq!(rec1["acceptedTokensPerPass"], 3.0);
    assert_eq!(rec1["draft"]["format"], "dflash2");
    assert_eq!(rec1["batchSpeculativeFallbacks"], 0);
    assert_eq!(rec1["draftFallback"], Value::Null);

    // 2. When BATCH_SPECULATIVE_NOT_ADMITTED fires, the tally surfaces it cleanly.
    let fallback_tally = crate::block_draft::SharedDecodeTally::default();
    let mut batch2 = make_batch_reqs(true);
    let results2 = run_vision_describe_batch_on_model(
        &model,
        "Qwen3.8 27B describer",
        "job-opt5-fallback",
        &mut batch2,
        &[],
        false,
        &fallback_tally,
        Some(&draft),
    )
    .expect("batch fallback to plain continuous decoding succeeds");
    assert_eq!(results2.len(), 2);
    let rec2 = &fallback_tally.lock().unwrap().record()["describe"];
    assert_eq!(rec2["proposer"], "none");
    assert_eq!(rec2["batchSpeculativeFallbacks"], 2);
    assert_eq!(rec2["draftFallback"], BATCH_SPECULATIVE_NOT_ADMITTED);
    assert_eq!(rec2["fallbacks"], json!([BATCH_SPECULATIVE_NOT_ADMITTED]));

    // 3. Optimized composition request drops speculation to Off + Linear.
    let opt_reqs = make_batch_reqs(false);
    for req in opt_reqs {
        assert_eq!(req.speculative, Some(Speculative::Off));
        assert_eq!(req.speculative_verify, SpeculativeVerify::Linear);
    }
}

/// SW-7428 (OPT-1): `JoyCaptionDescriber` propagates `admitted.composition.layer_residency` onto
/// `gen_core::LoadSpec::offload_policy` (`Sequential` under optimized composition, `Resident`
/// under resident composition).
#[tokio::test]
async fn joycaption_describer_propagates_layer_residency_to_load_spec_offload_policy() {
    use crate::admission::utility::LlmVlmComposition;
    use gen_core::core_llm::KvCompressionPolicy;
    use gen_core::OffloadPolicy;

    let (prompt, _) = DescribePrompt::for_instruction(DescribeModel::JoyCaption, None);
    let image = image::DynamicImage::ImageRgb8(image::RgbImage::new(8, 8));

    for (composition, expected_policy) in [
        (
            LlmVlmComposition::optimized(false),
            OffloadPolicy::Sequential,
        ),
        (
            LlmVlmComposition::resident(KvCompressionPolicy::Off),
            OffloadPolicy::Resident,
        ),
    ] {
        let seen_policy = Arc::new(Mutex::new(None));
        let loader_seen = seen_policy.clone();
        let describer = JoyCaptionDescriber::spawn_with_layer_residency(
            PathBuf::from("/models/joycaption"),
            "describe-joy-opt1".to_owned(),
            "mlx".to_owned(),
            composition.layer_residency,
            Box::new(move |id, spec| {
                assert_eq!(id, JOYCAPTION_REPO);
                *loader_seen.lock().unwrap() = Some(spec.offload_policy);
                Ok(Box::new(StubCaptioner {
                    descriptor: CaptionerDescriptor {
                        id: JOYCAPTION_REPO,
                        family: "joycaption",
                        backend: "stub",
                        capabilities: CaptionCapabilities::default(),
                    },
                    log: Arc::new(Mutex::new(CaptionLog::default())),
                    replies: Mutex::new(vec![full_reply("ok")].into()),
                    trip: None,
                }) as Box<dyn Captioner>)
            }),
        );
        let reply = describer
            .describe(image.clone(), &prompt, CancelFlag::new())
            .await
            .expect("worker call succeeds")
            .expect("stub caption succeeds");
        assert!(reply.contains("ok"));
        assert_eq!(
            *seen_policy.lock().unwrap(),
            Some(expected_policy),
            "JoyCaption LoadSpec must carry {expected_policy:?} for composition {composition:?}"
        );
    }
}

/// SW-7428 / NB6: `VisionCaptionerDescriber::with_composition` clears `mtp_head_source` when
/// `!composition.allow_mtp_head`, and `load_key` guards it regardless of builder call order.
#[test]
fn vision_captioner_with_composition_clears_and_guards_mtp_head_source() {
    use crate::admission::utility::LlmVlmComposition;
    use gen_core::core_llm::KvCompressionPolicy;

    let optimized = LlmVlmComposition::optimized(false);
    let resident = LlmVlmComposition::resident(KvCompressionPolicy::Off);

    // Chaining `with_mtp_head_source` before `with_composition(&optimized)` clears the MTP head.
    let cleared = VisionCaptionerDescriber::new(
        DescribeModel::Loop,
        PathBuf::from("/hub/loop-q4"),
        "job-loop-opt-a".to_owned(),
    )
    .with_mtp_head_source(Some("/hub/loop-mtp".to_owned()))
    .with_composition(&optimized);
    assert_eq!(cleared.load_key().0.mtp_head_source, None);

    // Chaining `with_mtp_head_source` after `with_composition(&optimized)` is still guarded in
    // `load_key`.
    let guarded = VisionCaptionerDescriber::new(
        DescribeModel::Loop,
        PathBuf::from("/hub/loop-q4"),
        "job-loop-opt-b".to_owned(),
    )
    .with_composition(&optimized)
    .with_mtp_head_source(Some("/hub/loop-mtp".to_owned()));
    assert_eq!(guarded.load_key().0.mtp_head_source, None);

    // Resident composition preserves the MTP head.
    let kept = VisionCaptionerDescriber::new(
        DescribeModel::Loop,
        PathBuf::from("/hub/loop-q4"),
        "job-loop-res".to_owned(),
    )
    .with_mtp_head_source(Some("/hub/loop-mtp".to_owned()))
    .with_composition(&resident);
    assert_eq!(
        kept.load_key().0.mtp_head_source.as_deref(),
        Some("/hub/loop-mtp")
    );
}

/// SW-7415 (E11, D2): Gemma 4 31B and 26B-A4B vision requests set `image_soft_token_budget` to
/// `560`, Fast sends thinking off, Thorough sends thinking on, and neither text-only condense nor
/// Qwen3.8/Qwen4/VisionCaptioner/Loop set `image_soft_token_budget`.
#[test]
fn gemma4_describe_requests_carry_560_soft_token_budget_and_review_modes() {
    use gen_core::core_llm::gemma4::ImageSoftTokenBudget;
    use gen_core::core_llm::{
        ImageRef, KvCompressionPolicy, Speculative, TextLlmCapabilities, ThinkingMode,
    };
    use sceneworks_core::dataset_batch_describe::{
        GEMMA4_26B_A4B_DESCRIBER, GEMMA4_31B_DESCRIBER, QWEN38_27B_DESCRIBER,
        QWEN4_35B_A3B_DESCRIBER,
    };

    let caps = TextLlmCapabilities {
        supports_vision: true,
        supports_thinking: true,
        image_soft_token_budgets: ImageSoftTokenBudget::SUPPORTED.to_vec(),
        ..Default::default()
    };
    let dummy_image = || ImageRef::new(16, 16, vec![0u8; 16 * 16 * 3]).unwrap();

    for describer in [&GEMMA4_31B_DESCRIBER, &GEMMA4_26B_A4B_DESCRIBER] {
        let model = DescribeModel::from_payload(Some(describer.repo)).unwrap();
        assert_eq!(model, DescribeModel::Tiered(describer));
        assert_eq!(model.speculative(), Some(Speculative::Auto));
        assert_eq!(
            model.image_soft_token_budget(),
            Some(ImageSoftTokenBudget::B560)
        );

        let fast = describe_request_for_model(
            model,
            "sys".to_owned(),
            "usr".to_owned(),
            dummy_image(),
            &caps,
            DescribeReviewMode::Fast,
            CancelFlag::new(),
            KvCompressionPolicy::Off,
        );
        assert_eq!(
            fast.image_soft_token_budget,
            Some(ImageSoftTokenBudget::B560)
        );
        assert_eq!(fast.thinking, ThinkingMode::Disabled);
        assert_eq!(fast.speculative, Some(Speculative::Auto));

        let thorough = describe_request_for_model(
            model,
            "sys".to_owned(),
            "usr".to_owned(),
            dummy_image(),
            &caps,
            DescribeReviewMode::Thorough,
            CancelFlag::new(),
            KvCompressionPolicy::Off,
        );
        assert_eq!(
            thorough.image_soft_token_budget,
            Some(ImageSoftTokenBudget::B560)
        );
        assert_eq!(thorough.thinking, ThinkingMode::Enabled);

        // Text-only condense never sets `image_soft_token_budget`.
        let condense = condense_request(
            model.speculative(),
            "sys".to_owned(),
            "usr".to_owned(),
            CancelFlag::new(),
            KvCompressionPolicy::Off,
        );
        assert_eq!(condense.image_soft_token_budget, None);
    }

    // Qwen3.8, Qwen4, VisionCaptioner, and Loop never set `image_soft_token_budget`.
    for other in [
        DescribeModel::VisionCaptioner,
        DescribeModel::JoyCaption,
        DescribeModel::Loop,
        DescribeModel::Tiered(&QWEN38_27B_DESCRIBER),
        DescribeModel::Tiered(&QWEN4_35B_A3B_DESCRIBER),
    ] {
        assert_eq!(other.image_soft_token_budget(), None, "{other:?}");
        let req = describe_request_for_model(
            other,
            "sys".to_owned(),
            "usr".to_owned(),
            dummy_image(),
            &caps,
            DescribeReviewMode::Fast,
            CancelFlag::new(),
            KvCompressionPolicy::Off,
        );
        assert_eq!(req.image_soft_token_budget, None, "{other:?}");
    }
}

#[tokio::test]
async fn vision_captioner_describer_retries_an_all_empty_json_reply() {
    use sceneworks_core::dataset_batch_describe::GEMMA4_26B_A4B_DESCRIBER;
    let real_describer = VisionCaptionerDescriber::new(
        DescribeModel::Tiered(&GEMMA4_26B_A4B_DESCRIBER),
        PathBuf::from("/tmp/unused"),
        "job-empty-retry".to_owned(),
    );
    assert_eq!(
        real_describer.parse_retries(),
        VISION_CAPTIONER_PARSE_RETRIES
    );

    struct RetryingStrictStub {
        inner: StubDescriber,
    }
    impl BatchDescriber for RetryingStrictStub {
        fn describe(
            &self,
            image: image::DynamicImage,
            prompt: &DescribePrompt,
            cancel: CancelFlag,
        ) -> DescribeFuture {
            self.inner.describe(image, prompt, cancel)
        }
        fn parse_retries(&self) -> usize {
            VISION_CAPTIONER_PARSE_RETRIES
        }
    }

    let (url, api) = spawn_stub_api().await;
    let stage = stage(url);
    let empty_object = r#"{"description":"","style":"","camera":"","composition":"","lighting":"","environment":"","pose":[]}"#;
    let two_fields = r#"{"description":"","style":"minimalist digital graphic","camera":"","composition":"a blue square centered in the frame","lighting":"","environment":"","pose":[]}"#;
    let describer = RetryingStrictStub {
        inner: StubDescriber::new(vec![
            Ok(Ok(empty_object.to_owned())),
            Ok(Ok(two_fields.to_owned())),
        ]),
    };
    run_job(
        &stage,
        one_image_payload(&stage, VISION_CAPTIONER_REPO),
        &describer,
    )
    .await
    .expect("completes after retry");
    let calls = describer.inner.calls.lock().unwrap();
    assert_eq!(calls.len(), 2, "one retry");
    assert!(
        !calls[0].1.contains(EMPTY_REPLY_RETRY_NOTE),
        "attempt 0 keeps the unmodified user prompt"
    );
    assert!(
        calls[1].1.contains(EMPTY_REPLY_RETRY_NOTE),
        "retry after an all-empty reply appends the non-empty guidance"
    );
    drop(calls);
    let completed = terminal(&api, "completed");
    assert_eq!(completed["message"], "Described 1 image(s).");
    let item = &stored_items(&api)[0];
    assert_eq!(item["failed"], false);
    assert_eq!(item["style"], "minimalist digital graphic");
    assert_eq!(item["composition"], "a blue square centered in the frame");
}

#[test]
fn bf16_tp2_plan_admits_dual_32gb_for_qwen38_and_dual_48gb_for_qwen4_while_preserving_fallbacks() {
    use sceneworks_core::dataset_batch_describe::{
        GEMMA4_31B_DESCRIBER, QWEN38_27B_DESCRIBER, QWEN4_35B_A3B_DESCRIBER,
    };

    // Dual 32 GB GPUs (30.5 GB free each): Qwen3.8-27B BF16 doesn't fit on 1 card (60 GB) -> TP=2!
    assert_eq!(
        resolve_bf16_tp2_plan(
            &QWEN38_27B_DESCRIBER,
            "bf16",
            Some(60.0),
            Some(30.5),
            Some([30.5, 31.0]),
            Some([32.0, 32.0]),
            false,
        ),
        Bf16Tp2Plan::TensorParallel2 {
            per_gpu_needed_gb: 30.0,
            min_pair_available_gb: 30.5,
        }
    );

    // Dual 32 GB GPUs with a 15 GB cached generator on GPU 0 (free=16, total=32): auto-TP=2 still
    // engages so the admission path evicts the cached generator before checking final free VRAM.
    assert_eq!(
        resolve_bf16_tp2_plan(
            &QWEN38_27B_DESCRIBER,
            "bf16",
            Some(60.0),
            Some(16.0),
            Some([16.0, 31.0]),
            Some([32.0, 32.0]),
            false,
        ),
        Bf16Tp2Plan::TensorParallel2 {
            per_gpu_needed_gb: 30.0,
            min_pair_available_gb: 16.0,
        }
    );

    // Dual 24 GB GPUs (total=24 < 30): auto-TP=2 does not engage (preserves single-GPU refusal).
    assert_eq!(
        resolve_bf16_tp2_plan(
            &QWEN38_27B_DESCRIBER,
            "bf16",
            Some(60.0),
            Some(23.0),
            Some([23.0, 23.0]),
            Some([24.0, 24.0]),
            false,
        ),
        Bf16Tp2Plan::SingleGpu
    );

    // Single 32 GB GPU (no peer card): stays SingleGpu -> preserves single-GPU refusal & q4 fallback.
    assert_eq!(
        resolve_bf16_tp2_plan(
            &QWEN38_27B_DESCRIBER,
            "bf16",
            Some(60.0),
            Some(30.5),
            None,
            None,
            false,
        ),
        Bf16Tp2Plan::SingleGpu
    );

    // Single 96 GB card (90 GB free): fits on 1 card -> stays SingleGpu unless explicitly forced.
    assert_eq!(
        resolve_bf16_tp2_plan(
            &QWEN38_27B_DESCRIBER,
            "bf16",
            Some(60.0),
            Some(90.0),
            Some([90.0, 90.0]),
            Some([96.0, 96.0]),
            false,
        ),
        Bf16Tp2Plan::SingleGpu
    );
    assert_eq!(
        resolve_bf16_tp2_plan(
            &QWEN38_27B_DESCRIBER,
            "bf16",
            Some(60.0),
            Some(90.0),
            Some([90.0, 90.0]),
            Some([96.0, 96.0]),
            true,
        ),
        Bf16Tp2Plan::TensorParallel2 {
            per_gpu_needed_gb: 30.0,
            min_pair_available_gb: 90.0,
        }
    );

    // Dual 48 GB GPUs (44 GB free each): Qwen4-35B-A3B BF16 (76 GB single / 40 GB per GPU) -> TP=2!
    assert_eq!(
        resolve_bf16_tp2_plan(
            &QWEN4_35B_A3B_DESCRIBER,
            "bf16",
            Some(76.0),
            Some(44.0),
            Some([44.0, 45.0]),
            Some([48.0, 48.0]),
            false,
        ),
        Bf16Tp2Plan::TensorParallel2 {
            per_gpu_needed_gb: 40.0,
            min_pair_available_gb: 44.0,
        }
    );

    // Quantized q4/q8 tiers and non-Qwen35 models (Gemma 4) never engage TP=2.
    assert_eq!(
        resolve_bf16_tp2_plan(
            &QWEN38_27B_DESCRIBER,
            "q4",
            Some(20.0),
            Some(16.0),
            Some([16.0, 16.0]),
            Some([32.0, 32.0]),
            true,
        ),
        Bf16Tp2Plan::SingleGpu
    );
    assert_eq!(
        resolve_bf16_tp2_plan(
            &GEMMA4_31B_DESCRIBER,
            "bf16",
            Some(64.0),
            Some(30.5),
            Some([30.5, 30.5]),
            Some([32.0, 32.0]),
            true,
        ),
        Bf16Tp2Plan::SingleGpu
    );

    // Asymmetric dual-96 GiB host: GPU 0 has 50 GiB free (+ 30 GiB cached generator), GPU 1 has
    // only 10 GiB free. Automatic TP=2 probes and evicts the generator (GPU 0 -> 80 GiB, GPU 1
    // stays 10 GiB < 30 GiB), then must fall through to single-GPU admission (which admits 80 >= 65)
    // instead of refusing; explicit TP=2 refuses because the requested pair is short.
    assert_eq!(
        resolve_bf16_tp2_plan(
            &QWEN38_27B_DESCRIBER,
            "bf16",
            Some(65.0),
            Some(50.0),
            Some([50.0, 10.0]),
            Some([96.0, 96.0]),
            false,
        ),
        Bf16Tp2Plan::TensorParallel2 {
            per_gpu_needed_gb: 30.0,
            min_pair_available_gb: 10.0,
        }
    );
    assert_eq!(
        decide_tp2_post_probe(false, 30.0, 10.0),
        Tp2PostProbeDecision::FallThroughSingleGpu
    );
    assert_eq!(
        decide_tp2_post_probe(true, 30.0, 10.0),
        Tp2PostProbeDecision::RefuseExplicitTp2
    );
    assert_eq!(
        decide_tp2_post_probe(false, 30.0, 31.0),
        Tp2PostProbeDecision::AdmitTp2
    );
    // And single-GPU admission after generator eviction admits GPU 0's 80 GiB >= 65 GiB floor.
    assert!(describer_fit_refusal(&QWEN38_27B_DESCRIBER, "bf16", Some(65.0), Some(80.0)).is_ok());
}

#[test]
fn gpu_pair_parsing_and_selection_supports_explicit_pairs_and_single_fallback() {
    use crate::admission::budget::apply_vram_cap_to_pair;
    use crate::fit_gate::VramBudget;
    use crate::gpu::{
        explicit_tp2_gpu_pair, parse_gpu_id_list, primary_gpu_id,
        select_tp2_pair_budgets_for_visible,
    };
    use crate::refine_model_cache::cached_refiner_gpu_credits_gb;
    use crate::DiscoveredGpu;
    use sceneworks_core::contracts::WorkerUtilizationSnapshot;

    assert_eq!(parse_gpu_id_list("0,1"), vec!["0", "1"]);
    assert_eq!(primary_gpu_id("0,1"), "0");
    assert_eq!(explicit_tp2_gpu_pair("0,1"), Some(("0", "1")));
    assert_eq!(explicit_tp2_gpu_pair("0,0"), None);
    assert_eq!(explicit_tp2_gpu_pair("0"), None);

    let make_gpu = |id: &str, free_mb: u64, total_mb: u64| DiscoveredGpu {
        id: id.to_owned(),
        name: format!("GPU {id}"),
        capabilities: Vec::new(),
        utilization: Some(WorkerUtilizationSnapshot {
            memory_free_mb: Some(free_mb),
            memory_total_mb: Some(total_mb),
            memory_used_mb: Some(total_mb - free_mb),
            gpu_load_percent: None,
        }),
    };
    let gpus = vec![
        make_gpu("0", 31_744, 32_768),
        make_gpu("1", 30_720, 32_768),
        make_gpu("2", 47_104, 49_152),
    ];
    let pair = select_tp2_pair_budgets_for_visible("0,1", &gpus[..2], None)
        .expect("explicit pair resolves");
    assert!((pair[0].0 - 31.0).abs() < 1e-6);
    assert!((pair[1].0 - 30.0).abs() < 1e-6);

    // Unset CUDA_VISIBLE_DEVICES: logical ordinals [0, 1] are physical GPUs 0 and 1.
    let auto_pair =
        select_tp2_pair_budgets_for_visible("0", &gpus[..2], None).expect("peer discovered");
    assert!((auto_pair[0].0 - 31.0).abs() < 1e-6);
    assert!((auto_pair[1].0 - 30.0).abs() < 1e-6);

    // Supervisor-spawned single-GPU worker (CUDA_VISIBLE_DEVICES="0" on a 2-GPU host): must NOT
    // report a TP=2 pair, because candle-llm can only see 1 CUDA device.
    assert!(select_tp2_pair_budgets_for_visible("0", &gpus[..2], Some("0")).is_none());
    assert!(select_tp2_pair_budgets_for_visible("0", &gpus[..2], Some("")).is_none());
    assert!(select_tp2_pair_budgets_for_visible("0", &gpus[..2], Some("-1")).is_none());

    // CUDA_VISIBLE_DEVICES="1,0" with selector "0,1" must keep logical CUDA ordinal order [gpu1, gpu0]
    // so a resident TP=1 refiner on logical GPU 0 (physical GPU 1) credits physical GPU 1, not GPU 0.
    let reordered_gpus = vec![
        make_gpu("0", 31_744, 32_768), // physical 0 = logical 1 (free 31 GB)
        make_gpu("1", 12_288, 32_768), // physical 1 = logical 0 (free 12 GB, holds 20 GB TP=1 refiner)
    ];
    let reordered = select_tp2_pair_budgets_for_visible("0,1", &reordered_gpus, Some("1,0"))
        .expect("reordered visibility keeps logical order");
    assert!((reordered[0].0 - 12.0).abs() < 1e-6);
    assert!((reordered[1].0 - 31.0).abs() < 1e-6);
    let (credit_g0, credit_g1) = cached_refiner_gpu_credits_gb(20.0, 1);
    let credited_0 = crate::fit_gate::with_reclaimable(
        VramBudget {
            free_gb: reordered[0].0,
            total_gb: reordered[0].1,
        },
        credit_g0,
    );
    let credited_1 = crate::fit_gate::with_reclaimable(
        VramBudget {
            free_gb: reordered[1].0,
            total_gb: reordered[1].1,
        },
        credit_g1,
    );
    assert!((credited_0.free_gb - 32.0).abs() < 1e-6);
    assert!((credited_1.free_gb - 31.0).abs() < 1e-6);

    // CUDA_VISIBLE_DEVICES="1,2" on a 3-GPU host maps logical ordinals [0, 1] to physical [1, 2].
    let mapped = select_tp2_pair_budgets_for_visible("1,2", &gpus, Some("1,2"))
        .expect("visible pair [1,2] resolves");
    assert!((mapped[0].0 - 30.0).abs() < 1e-6);
    assert!((mapped[1].0 - 46.0).abs() < 1e-6);
    // Logical "0,1" also matches when CUDA_VISIBLE_DEVICES="1,2" exposes those two cards.
    let mapped_logical = select_tp2_pair_budgets_for_visible("0,1", &gpus, Some("1,2"))
        .expect("logical 0,1 resolves to visible [1,2]");
    assert!((mapped_logical[0].0 - 30.0).abs() < 1e-6);
    assert!((mapped_logical[1].0 - 46.0).abs() < 1e-6);
    // Requesting "1,2" when CUDA_VISIBLE_DEVICES is unset fails closed because candle-llm opens
    // logical ordinals 0 and 1 (physical 0 and 1), not physical 1 and 2.
    assert!(select_tp2_pair_budgets_for_visible("1,2", &gpus, None).is_none());

    // Single-GPU host returns None so single-GPU fallback stays intact.
    assert!(select_tp2_pair_budgets_for_visible("0", &gpus[..1], None).is_none());

    // SCENEWORKS_CUDA_VRAM_CAP_GB caps both cards and never fabricates a second card from None.
    let capped = apply_vram_cap_to_pair(
        Some([
            VramBudget {
                free_gb: 94.0,
                total_gb: 96.0,
            },
            VramBudget {
                free_gb: 92.0,
                total_gb: 96.0,
            },
        ]),
        Some(24.0),
    )
    .expect("capped pair");
    assert_eq!(capped[0].free_gb, 24.0);
    assert_eq!(capped[0].total_gb, 24.0);
    assert_eq!(capped[1].free_gb, 24.0);
    assert_eq!(capped[1].total_gb, 24.0);
    assert!(apply_vram_cap_to_pair(None, Some(24.0)).is_none());

    // TP-aware refiner credit splits TP=2 across both cards and keeps TP=1 solely on GPU 0.
    assert_eq!(cached_refiner_gpu_credits_gb(20.0, 1), (20.0, 0.0));
    assert_eq!(cached_refiner_gpu_credits_gb(70.0, 2), (35.0, 35.0));
}
