//! Bind imported weights to the same shipped model policy and component closure as a base model.
//!
//! The provider adapter owns whether a loader accepts replacement components. The product registry
//! supplies defaults and companion downloads; imported identity, primary paths and provenance never
//! come from the parent.
use serde_json::{Map, Value};

pub fn adapter(family: &str) -> Option<&'static gen_core::CheckpointAdapterRegistration> {
    let family = crate::model_family::exact_identity(family)?;
    gen_core::CHECKPOINT_ADAPTERS.iter().find(|adapter| {
        crate::model_family::exact_identity(adapter.compatibility_projection.family) == Some(family)
    })
}

/// The base provider this imported checkpoint names, among those its loader accepts. `None` runs the
/// family's default: tensors cannot tell fine-tunes of one architecture apart, so nothing else is
/// ever inferred.
pub fn bound_provider(entry: &Map<String, Value>) -> Option<&'static str> {
    let named = entry.get("baseModel").and_then(Value::as_str)?;
    adapter(entry.get("family").and_then(Value::as_str)?)?
        .loader_reuse?
        .provider_ids()
        .find(|id| *id == named)
}

pub fn bound_base(entry: &Map<String, Value>) -> Result<Option<Value>, String> {
    let Some(family) = entry.get("family").and_then(Value::as_str) else {
        return Ok(None);
    };
    let Some(reuse) = adapter(family).and_then(|adapter| adapter.loader_reuse) else {
        return Ok(None);
    };
    let id = entry
        .get("baseModel")
        .and_then(Value::as_str)
        .unwrap_or(reuse.provider_id);
    let base = crate::registry::builtin_model_spec(id)
        .ok_or_else(|| format!("The compatible base model {id:?} is not available"))?;
    if crate::model_family::exact_identity(&base.product.family)
        != crate::model_family::exact_identity(family)
    {
        return Err(format!(
            "The base model {id:?} is incompatible with checkpoint family {family:?}"
        ));
    }
    // A binding to a different provider can select a different numerical/configuration policy even
    // within one architecture. Accept only the providers the adapter declares.
    if !reuse.provider_ids().any(|accepted| accepted == id) {
        return Err(format!(
            "This checkpoint loader requires compatible base {:?}, not {id:?}",
            reuse.provider_ids().collect::<Vec<_>>()
        ));
    }
    if entry
        .get("policyModel")
        .is_some_and(|policy| policy.as_str() != Some(id))
    {
        return Err(format!(
            "Checkpoint policyModel must match the registered compatible base {id:?}"
        ));
    }
    Ok(Some(
        serde_json::to_value(&base.product).expect("serializable base product"),
    ))
}

pub fn apply_bound_base_defaults(entry: &mut Map<String, Value>) -> Result<(), String> {
    let Some(base) = bound_base(entry)? else {
        return Ok(());
    };
    let base = base.as_object().expect("base product object");
    entry.insert("baseModel".into(), base["id"].clone());
    entry.insert("policyModel".into(), base["id"].clone());
    for key in [
        "defaults",
        "limits",
        "image",
        "ui",
        "loraCompatibility",
        "capabilities",
        "adapter",
    ] {
        if let Some(value) = base.get(key) {
            match (entry.get_mut(key), value) {
                (Some(Value::Object(existing)), Value::Object(defaults)) => {
                    for (field, value) in defaults {
                        existing
                            .entry(field.clone())
                            .or_insert_with(|| value.clone());
                    }
                }
                (None, _) => {
                    entry.insert(key.into(), value.clone());
                }
                _ => {}
            }
        }
    }
    // Companions are immutable product declarations, not author supplied host paths. Never copy
    // the base's primary download or paths: the imported checkpoint owns the transformer bytes.
    entry.insert(
        "downloads".into(),
        Value::Array(component_downloads(&Value::Object(base.clone()))),
    );
    let conditional = crate::moss_image::import_conditional_components(base);
    if conditional.is_empty() {
        entry.remove("conditionalComponents");
    } else {
        entry.insert("conditionalComponents".into(), Value::Array(conditional));
    }
    Ok(())
}

/// Give a MOSS checkpoint imported by an earlier version every control its base has now. Import
/// copies them into the entry, so without this a change to the base would need a re-import. Saved
/// defaults stay; only absent ones are filled. The family keeps its import spelling, which is what
/// engine routing matches.
pub fn refresh_bound_moss_surface(entry: &mut Value) -> Result<(), String> {
    let Some(object) = entry.as_object_mut() else {
        return Ok(());
    };
    let policy = object.get("policyModel").and_then(Value::as_str);
    if !policy.is_some_and(crate::moss_image::is_moss)
        || policy == object.get("id").and_then(Value::as_str)
    {
        return Ok(());
    }
    let Some(base) = bound_base(object)? else {
        return Ok(());
    };
    let base = base.as_object().expect("base product object");
    let conditional = crate::moss_image::import_conditional_components(base);
    object.insert("conditionalComponents".into(), Value::Array(conditional));
    for key in ["capabilities", "limits", "image"] {
        if let Some(value) = base.get(key) {
            object.insert(key.into(), value.clone());
        }
    }
    if let (Some(defaults), Some(saved)) = (
        base.get("defaults").and_then(Value::as_object),
        object
            .entry("defaults")
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut(),
    ) {
        for (key, value) in defaults {
            saved.entry(key.clone()).or_insert_with(|| value.clone());
        }
    }
    Ok(())
}

/// Root files retained when a checkpoint substitutes the base's learned component.
pub fn is_base_descriptor(name: &str) -> bool {
    !name.ends_with(".index.json")
        && ![".safetensors", ".gguf", ".bin", ".pt", ".pth"]
            .iter()
            .any(|suffix| name.ends_with(suffix))
}

/// The existing base component closure plus the architecture descriptors needed by its loader.
/// Used both by import acquisition and by persisted repair/portable declarations.
pub fn component_downloads(base: &Value) -> Vec<Value> {
    let mut rows: Vec<_> = base
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|row| row.get("coRequisite").and_then(Value::as_bool) == Some(true))
        .cloned()
        .collect();
    if let Some(mut primary) = crate::model_artifacts::artifact_selection::model_download(base) {
        let files: Vec<_> = primary
            .get("files")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|file| file.as_str().is_some_and(is_base_descriptor))
            .cloned()
            .collect();
        if !files.is_empty() {
            primary["files"] = Value::Array(files);
            primary["coRequisite"] = Value::Bool(true);
            primary["componentId"] = Value::String("import_base_config".into());
            primary
                .as_object_mut()
                .expect("primary download object")
                .remove("estimatedSizeBytes");
            rows.push(primary);
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn import_purposes(entry: &Map<String, Value>) -> Vec<String> {
        let purposes: std::collections::BTreeSet<_> = entry["conditionalComponents"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row["requiredFor"].as_array().unwrap())
            .map(|purpose| purpose.as_str().unwrap().to_owned())
            .collect();
        purposes.into_iter().collect()
    }
    #[test]
    fn imported_identity_and_primary_survive_base_policy_inheritance() {
        let mut entry = json!({"id":"serenity","family":"moss-image","paths":{"model":"owned/model"},"source":{"provider":"local"},"defaults":{"steps":20}}).as_object().unwrap().clone();
        apply_bound_base_defaults(&mut entry).unwrap();
        assert_eq!(entry["id"], "serenity");
        assert_eq!(entry["paths"]["model"], "owned/model");
        assert_eq!(entry["source"]["provider"], "local");
        assert_eq!(entry["baseModel"], "moss_image_base");
        assert_eq!(entry["family"], "moss-image");
        assert_eq!(entry["defaults"]["steps"], 20);
        assert_eq!(entry["defaults"]["schedulerShift"], 5);
        assert!(entry["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["coRequisite"] == true));
    }
    #[test]
    fn an_import_can_name_sft_and_gets_its_sampling_and_unmerged_step_modes() {
        let mut entry = json!({"id":"sft-int8","family":"moss-image","baseModel":"moss_image_sft"})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(bound_provider(&entry), Some("moss_image_sft"));
        apply_bound_base_defaults(&mut entry).unwrap();
        assert_eq!(entry["policyModel"], "moss_image_sft");
        assert!(entry["limits"]["samplers"]
            .as_array()
            .unwrap()
            .contains(&json!("er_sde")));
        assert_eq!(
            import_purposes(&entry),
            [
                "moss_dmd2_bf16",
                "moss_dmd_unmerged_bf16",
                "moss_turbo4_bf16",
                "moss_turbo8_bf16"
            ]
        );
        // An unnamed base keeps the family default; tensors cannot tell the two apart.
        let unnamed = json!({"id":"x","family":"moss-image"});
        assert_eq!(bound_provider(unnamed.as_object().unwrap()), None);
        let mut base = unnamed.as_object().unwrap().clone();
        apply_bound_base_defaults(&mut base).unwrap();
        assert_eq!(base["policyModel"], "moss_image_base");
        assert_eq!(
            import_purposes(&base),
            [
                "moss_dmd2_bf16",
                "moss_dmd_unmerged_bf16",
                "moss_turbo8_bf16"
            ]
        );
    }
    /// The catalog copy an earlier version wrote: no step modes, no sampling menus, fewer sizes.
    #[test]
    fn an_earlier_moss_import_gains_every_control_of_its_base() {
        let mut entry = json!({"id":"serenity","type":"image","family":"moss-image","baseModel":"moss_image_base",
            "policyModel":"moss_image_base","importSourceShape":"transformer_file",
            "paths":{"model":"owned/model"},
            "downloads":[{"repo":"kept","coRequisite":true}],"capabilities":["text_to_image"],
            "defaults":{"steps":20,"scheduler":"simple"},"limits":{"resolutions":["1024x1024"]}});
        refresh_bound_moss_surface(&mut entry).unwrap();
        assert_eq!(
            import_purposes(entry.as_object().unwrap()),
            [
                "moss_dmd2_bf16",
                "moss_dmd_unmerged_bf16",
                "moss_turbo8_bf16"
            ]
        );
        let base = serde_json::to_value(
            &crate::registry::builtin_model_spec("moss_image_base")
                .unwrap()
                .product,
        )
        .unwrap();
        for key in ["capabilities", "limits", "image"] {
            assert_eq!(entry[key], base[key], "{key}");
        }
        assert!(entry["limits"]["schedulers"]
            .as_array()
            .unwrap()
            .contains(&json!("simple")));
        assert_eq!(entry["defaults"]["steps"], 20);
        assert_eq!(entry["defaults"]["scheduler"], "simple");
        assert_eq!(entry["defaults"]["sampler"], "euler");
        assert_eq!(entry["downloads"][0]["repo"], "kept");
        assert_eq!(entry["paths"]["model"], "owned/model");
        // The studio shows an option when its predicate matches the model, so both must match alike.
        let none = json!({});
        for spec in sceneworks_options::registry() {
            // The in-job prompt enhancer is gated by model id (enqueue shape, options, worker and
            // its recorded fact), so imports do not offer it yet; their surface omits the flag.
            if [
                "advanced.enhancePrompt",
                "advanced.enhanceMaxTokens",
                "advanced.enhanceTemperature",
            ]
            .contains(&spec.id)
            {
                assert!(entry["ui"].get("promptEnhance").is_none(), "{}", spec.id);
                continue;
            }
            for operation in ["text_to_image", "edit_image"] {
                let applies = |model: &Value| {
                    spec.applies_when
                        .matches(&sceneworks_options::OptionContext {
                            operation,
                            model,
                            features: &none,
                            target: &none,
                        })
                };
                assert_eq!(applies(&entry), applies(&base), "{} {operation}", spec.id);
            }
        }
        // Engine routing looks the import up by its own family spelling.
        for backend in ["candle", "mlx"] {
            for loras in [json!([]), json!([{"id":"style","weight":0.8}])] {
                let payload = json!({"model":"serenity","mode":"text_to_image","prompt":"a fox",
                    "modelManifestEntry":entry,"loras":loras,
                    "advanced":{"sampler":"euler","scheduler":"simple",
                        "mossImage":{"acceleration":"turbo8_bf16"}}});
                assert!(
                    crate::jobs_store::imported_image_request_provider_eligible(
                        "serenity",
                        payload.as_object().unwrap(),
                        backend
                    ),
                    "{backend} {loras}"
                );
            }
        }
        // Built-in rows and other families are left alone.
        for other in [
            json!({"id":"moss_image_base","policyModel":"moss_image_base"}),
            json!({"id":"mine","family":"krea_2","policyModel":"krea_2_raw"}),
            json!({"id":"plain"}),
        ] {
            let mut entry = other.clone();
            refresh_bound_moss_surface(&mut entry).unwrap();
            assert_eq!(entry, other);
        }
    }
    #[test]
    fn incompatible_base_cannot_supply_components_or_policy() {
        let entry = json!({"family":"moss-image","baseModel":"krea_2_raw"})
            .as_object()
            .unwrap()
            .clone();
        assert!(bound_base(&entry).unwrap_err().contains("incompatible"));
        let entry =
            json!({"family":"moss-image","baseModel":"moss_image_base","policyModel":"krea_2_raw"})
                .as_object()
                .unwrap()
                .clone();
        assert!(bound_base(&entry).unwrap_err().contains("policyModel"));
    }
}
