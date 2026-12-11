//! Weights-free native catalog evidence for the portable training policy.
use sceneworks_core::training::*;
use serde_json::json;

#[test]
fn every_real_training_target_default_passes_portable_policy_on_both_catalog_projections() {
    for candle in [false, true] {
        let catalog = effective_training_targets_for_candle(candle);
        for target in &catalog.targets {
            let facts = serde_json::to_value(target).unwrap();
            let payload = json!({"targetId": target.id, "datasetId": "dataset", "outputName": "adapter", "dryRun": false, "config": target.defaults});
            validate(
                "training",
                payload.as_object().unwrap(),
                facts.as_object().unwrap(),
            )
            .unwrap_or_else(|error| panic!("candle={candle}/{}: {error:?}", target.id));
        }
    }
}

#[test]
fn native_config_and_portable_boundaries_share_limits_and_preserve_catalog_metadata() {
    let target = builtin_training_targets()
        .targets
        .into_iter()
        .find(|target| target.id == "z_image_turbo_lora")
        .unwrap();
    let mut config = target.defaults.clone();
    config.rank = 129;
    let expected =
        policy_refusal(validate_training_config_for_target(&target, &config).unwrap_err());
    let payload = json!({"plan": {"target": {"targetId": target.id, "kernel": target.kernel, "baseModel": target.base_model}, "config": config}});
    let facts = serde_json::to_value(&target).unwrap();
    assert_eq!(
        validate(
            "lora_train",
            payload.as_object().unwrap(),
            facts.as_object().unwrap()
        )
        .unwrap_err(),
        expected
    );
    assert_eq!(expected.code, "training_target_limit");
    assert_eq!(expected.context["maximum"], 128);
}

/// SW-7507: `optimizerDCoef` is refused where the trainer would refuse it (not a number greater
/// than 0) or ignore it (any optimizer but Prodigy), and accepted on Prodigy.
///
/// *Mutation that reds this:* dropping `validate_prodigy_d_coef` from
/// `validate_training_config_for_target`.
#[test]
fn the_prodigy_d_coef_is_refused_outside_its_domain_and_off_prodigy() {
    let target = builtin_training_targets()
        .targets
        .into_iter()
        .find(|target| target.id == "z_image_turbo_lora")
        .unwrap();
    let with = |optimizer: &str, d_coef: serde_json::Value| {
        let mut config = target.defaults.clone();
        config.optimizer = optimizer.to_owned();
        config.advanced.insert("optimizerDCoef".to_owned(), d_coef);
        validate_training_config_for_target(&target, &config)
    };
    with("prodigyopt", json!(0.5)).expect("Prodigy with a positive d_coef");
    for bad in [
        json!(0),
        json!(-1.0),
        json!("0.5"),
        json!(1e300),
        json!(null),
    ] {
        let error = with("prodigyopt", bad.clone()).expect_err("out of domain");
        assert!(
            error.to_string().contains("optimizerDCoef"),
            "{bad}: {error}"
        );
    }
    let error = with("adamw", json!(1.0)).expect_err("only Prodigy reads it");
    assert!(error.to_string().contains("Prodigy"), "{error}");
}

/// SW-7507: the Krea control trainer always runs its own two-group AdamW, so the target offers
/// only that optimizer. *Mutation that reds this:* restoring the generic optimizer list.
#[test]
fn the_krea_control_target_offers_only_the_optimizer_its_trainer_runs() {
    let target = builtin_training_targets()
        .targets
        .into_iter()
        .find(|target| target.id == "krea_2_control")
        .unwrap();
    assert_eq!(target.limits["optimizers"], json!(["adamw"]));
    assert_eq!(target.defaults.optimizer, "adamw");
}
