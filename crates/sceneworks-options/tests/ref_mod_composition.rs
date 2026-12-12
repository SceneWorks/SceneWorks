//! SW-6059: the portable (engine-free) half of the shared RefMod composition parity table — the
//! shape verdict and the contribution rule every shape gate and scheduler claim runs. The typed
//! half (`sceneworks-core::refmod::compose`) runs the same table through the engine resolver.

use sceneworks_options::ref_mods::{
    contributing_ref_mod_count, raw_ref_mod_composition_error, raw_ref_mod_ids_error,
    RefModSelection,
};
use serde_json::Value;

const CASES: &str = include_str!("fixtures/ref_mod_composition_cases.json");

#[test]
fn shape_and_contribution_verdicts_match_the_table() {
    let table: Value = serde_json::from_str(CASES).unwrap();
    for case in table["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let expect = &case["expect"];
        let composition = case.get("refModComposition");
        let shape_ok = raw_ref_mod_ids_error(&case["refModIds"]).is_none()
            && composition.is_none_or(|value| raw_ref_mod_composition_error(value).is_none());
        assert_eq!(
            Some(shape_ok),
            expect["shapeOk"].as_bool(),
            "{name}: portable shape verdict"
        );
        if expect["ok"].as_bool() == Some(true) {
            let selections: Vec<RefModSelection> =
                serde_json::from_value(case["refModIds"].clone()).unwrap();
            assert_eq!(
                Some(contributing_ref_mod_count(&selections, composition) > 0),
                expect["contributes"].as_bool(),
                "{name}: contribution verdict"
            );
            // The typed selection round-trips the authored wire object (strength defaulted).
            for (selection, authored) in
                selections.iter().zip(case["refModIds"].as_array().unwrap())
            {
                let back = serde_json::to_value(selection).unwrap();
                assert_eq!(
                    back["options"],
                    authored.get("options").cloned().unwrap_or(Value::Null),
                    "{name}"
                );
            }
        }
    }
}
