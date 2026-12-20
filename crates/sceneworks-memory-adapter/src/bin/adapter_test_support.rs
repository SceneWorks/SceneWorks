//! Filesystem fixtures shared by the two capture binaries, compiled only in test harnesses.
//! A test owns `Fixtures`; returned paths borrow its lifetime by convention and every TempDir
//! remains retained until that test finishes. No global paths or leaked directories.
use gen_core::WeightsSource;
use sceneworks_memory_adapter::registered_route::{
    resolve_planned_route_with_env_keys, CatalogRef,
};
use serde_json::{json, Value};
use std::{cell::RefCell, path::PathBuf};

#[derive(Default)]
pub(crate) struct Fixtures(RefCell<Vec<tempfile::TempDir>>);

impl Fixtures {
    /// Return an absent child path, retaining its private temporary parent for the whole test.
    pub(crate) fn path(&self, label: &str) -> PathBuf {
        let temporary = tempfile::Builder::new()
            .prefix(label)
            .tempdir()
            .expect("create fixture parent");
        let path = temporary.path().join("fixture");
        self.0.borrow_mut().push(temporary);
        path
    }

    pub(crate) fn snapshot(&self, repository: &str, revision: &str, tier: Option<&str>) -> PathBuf {
        let mut path = self
            .path("snapshot")
            .join(format!("models--{}", repository.replace('/', "--")))
            .join("snapshots")
            .join(revision);
        if let Some(tier) = tier {
            path.push(tier);
        }
        std::fs::create_dir_all(&path).expect("create snapshot fixture");
        path
    }
}

/// The catalog harness binds the shared upstream root and both staged H3 tier
/// components. Exercise the real registry and generic LoadSpec on each lane.
pub(crate) fn assert_packed_h3_sources(catalog: &CatalogRef<'_>) {
    let plan: Value = serde_json::from_str(include_str!(
        "../../../../config/memory-calibration-plan.json"
    ))
    .unwrap();
    let fixtures = Fixtures::default();
    let upstream = fixtures.path("h3-upstream");
    for tier in ["q4", "q8"] {
        let key = format!("minimax_h3:{tier}:{}:optimized", catalog.backend);
        let row = &plan["anchors"][&key];
        let tier_root = fixtures.path("h3-tier").join(tier);
        let dit = tier_root.join("transformer");
        let text_encoder = tier_root.join("text_encoder");
        let env = std::collections::BTreeMap::from([
            ("SCENEWORKS_ADAPTER_WEIGHTS_ROOT", &upstream),
            ("SCENEWORKS_ADAPTER_COMPONENT_TRANSFORMER", &dit),
            ("SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER", &text_encoder),
        ]);
        let keys = env.keys().map(|key| (*key).to_owned()).collect::<Vec<_>>();
        let request = json!({
            "action": "validate_plan",
            "planned": { "backend": catalog.backend, "loadShape": row["loadShape"],
                "fixture": row["fixture"], "calibrationFingerprint": row["calibrationFingerprint"],
                "target": { "modelId": "minimax_h3", "tier": tier, "provider": row["provider"],
                    "mode": row["mode"], "overlay": row["overlay"], "geometry": row["geometry"] },
                "strategy": row["strategy"] },
        });
        let resolved = resolve_planned_route_with_env_keys(
            catalog,
            &request,
            &|key| env.get(key).map(|path| path.to_string_lossy().into_owned()),
            Some(&keys),
        )
        .unwrap_or_else(|error| panic!("{key}: {error}"));
        assert_eq!(
            resolved.load_spec.weights,
            WeightsSource::Dir(upstream.clone()),
            "{key}"
        );
        assert_eq!(
            resolved.load_spec.components.get("transformer"),
            Some(&WeightsSource::Dir(dit)),
            "{key}"
        );
        assert_eq!(
            resolved.load_spec.components.get("text_encoder"),
            Some(&WeightsSource::Dir(text_encoder)),
            "{key}"
        );
        assert_eq!(resolved.load_spec.components.len(), 2, "{key}");
    }
}

#[test]
fn fixture_scope_keeps_nested_paths_alive_and_removes_them_on_drop() {
    let path;
    {
        let fixtures = Fixtures::default();
        path = fixtures.snapshot("owner/model", "revision", Some("q4"));
        std::fs::write(path.join("sentinel"), b"fixture").unwrap();
        assert!(path.join("sentinel").is_file());
    }
    assert!(!path.exists());
}
