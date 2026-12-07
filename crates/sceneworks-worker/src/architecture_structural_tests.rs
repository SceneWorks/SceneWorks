//! Structural rules are parsed as Rust/TOML, independently of the human-readable matrix.
//! No provider is loaded or executed. Parsing includes inactive platform code and include! files.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use quote::ToTokens;
use syn::parse::{Parse, ParseStream};
use syn::visit::{self, Visit};
use syn::{Expr, Item, Pat, Token};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn parse(source: &str) -> syn::File {
    syn::parse_file(source).expect("architecture input must be valid Rust, including inactive cfgs")
}

struct StringEnum {
    name: syn::Ident,
    variants: BTreeMap<String, String>,
}
impl Parse for StringEnum {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        input.call(syn::Attribute::parse_outer)?;
        input.parse::<syn::Visibility>()?;
        input.parse::<Token![enum]>()?;
        let name = input.parse()?;
        let body;
        syn::braced!(body in input);
        let mut variants = BTreeMap::new();
        while !body.is_empty() {
            body.call(syn::Attribute::parse_outer)?;
            let variant: syn::Ident = body.parse()?;
            body.parse::<Token![=>]>()?;
            let wire: syn::LitStr = body.parse()?;
            if variants.insert(variant.to_string(), wire.value()).is_some() {
                return Err(body.error("duplicate string-enum variant"));
            }
            if !body.is_empty() {
                body.parse::<Token![,]>()?;
            }
        }
        Ok(Self { name, variants })
    }
}

pub(super) fn enum_variants(source: &str, name: &str) -> BTreeMap<String, String> {
    parse(source)
        .items
        .into_iter()
        .filter_map(|item| match item {
            Item::Macro(item) if item.mac.path.is_ident("string_enum") => {
                Some(syn::parse2::<StringEnum>(item.mac.tokens).expect("string_enum syntax"))
            }
            _ => None,
        })
        .find(|item| item.name == name)
        .unwrap_or_else(|| panic!("missing string_enum {name}"))
        .variants
}

fn pattern_variants(pattern: &Pat, enum_name: &str, out: &mut BTreeSet<String>) {
    match pattern {
        Pat::Path(path) => {
            let parts: Vec<_> = path.path.segments.iter().collect();
            if parts.len() >= 2 && parts[parts.len() - 2].ident == enum_name {
                out.insert(parts.last().unwrap().ident.to_string());
            }
        }
        Pat::Or(or) => {
            for case in &or.cases {
                pattern_variants(case, enum_name, out);
            }
        }
        Pat::Paren(paren) => pattern_variants(&paren.pat, enum_name, out),
        // Unknown(String) is intentionally excluded: this guard checks known contracts, not
        // the forward-compatibility catchall required by the non_exhaustive external enum.
        _ => {}
    }
}

fn job_type_match(expr: &Expr) -> bool {
    matches!(expr, Expr::Field(field)
        if matches!(&field.member, syn::Member::Named(name) if name == "job_type")
        && matches!(field.base.as_ref(), Expr::Path(path) if path.path.is_ident("job")))
}

fn function(source: &str, name: &str) -> syn::ItemFn {
    parse(source)
        .items
        .into_iter()
        .find_map(|item| match item {
            Item::Fn(item) if item.sig.ident == name => Some(item),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing function {name}"))
}

pub(super) fn dispatch_variants(source: &str, function_name: &str) -> BTreeSet<String> {
    dispatch_variants_for(source, function_name, true, false)
}

fn dispatch_variants_for(
    source: &str,
    function_name: &str,
    mac: bool,
    candle: bool,
) -> BTreeSet<String> {
    struct Matches {
        sets: Vec<BTreeSet<String>>,
        mac: bool,
        candle: bool,
    }
    impl<'ast> Visit<'ast> for Matches {
        fn visit_expr_match(&mut self, node: &'ast syn::ExprMatch) {
            if job_type_match(&node.expr) {
                let mut variants = BTreeSet::new();
                for arm in &node.arms {
                    let active = arm.attrs.iter().all(|attr| {
                        assert!(
                            !attr.path().is_ident("cfg_attr"),
                            "conditional dispatch cfg needs an explicit architecture decision"
                        );
                        !attr.path().is_ident("cfg")
                            || cfg_meta(
                                &attr.parse_args().expect("cfg syntax"),
                                self.mac,
                                self.candle,
                                false,
                            )
                            .expect("dispatch cfg must be decidable for native and neither lanes")
                    });
                    // A guarded arm can refuse every instance; inactive cfg arms must not fill
                    // a hole on another platform. Unknown(String) remains the external catchall.
                    if active && arm.guard.is_none() {
                        pattern_variants(&arm.pat, "JobType", &mut variants);
                    }
                }
                self.sets.push(variants);
            }
            visit::visit_expr_match(self, node);
        }
    }
    let function = function(source, function_name);
    let mut matches = Matches {
        sets: Vec::new(),
        mac,
        candle,
    };
    matches.visit_block(&function.block);
    assert_eq!(
        matches.sets.len(),
        1,
        "{function_name} must have one job-type match"
    );
    matches.sets.pop().unwrap()
}

#[test]
fn dispatch_and_both_routing_oracles_decide_every_known_job_kind() {
    let expected = enum_variants(super::CONTRACTS, "JobType")
        .into_keys()
        .collect::<BTreeSet<_>>();
    let gaps = include_str!("../../sceneworks-core/src/jobs_store/routing/gaps.rs");
    for (source, name) in [
        (super::UTILITY_DISPATCH, "dispatch_utility_job"),
        (gaps, "mac_rust_supported"),
        (gaps, "candle_supported"),
    ] {
        for (mac, candle) in [(true, false), (true, true), (false, true)] {
            assert_eq!(
                dispatch_variants_for(source, name, mac, candle),
                expected,
                "{name}: each native lane needs an explicit decision for every known job kind"
            );
        }
    }
    // The neither-backend worker intentionally has no handlers for these native-only jobs.
    // Preserve that boundary rather than broadening runtime policy to satisfy a source guard.
    let native_only: BTreeSet<String> = [
        "PoseDetect",
        "KpsExtract",
        "ImageUpscale",
        "DatasetUpscale",
        "ImageSegment",
        "ImageDepth",
        "ImageDlss5",
        "VideoUpscale",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert_eq!(
        dispatch_variants_for(
            super::UTILITY_DISPATCH,
            "dispatch_utility_job",
            false,
            false
        ),
        expected.difference(&native_only).cloned().collect()
    );
}

#[test]
fn worker_entry_delegates_to_the_guarded_dispatcher() {
    struct Calls {
        target: &'static str,
        count: usize,
    }
    impl<'ast> Visit<'ast> for Calls {
        fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
            if matches!(call.func.as_ref(), Expr::Path(path) if path.path.is_ident(self.target)) {
                self.count += 1;
            }
            visit::visit_expr_call(self, call);
        }
    }
    for (caller, target) in [
        ("run_utility_job", "run_utility_job_inner"),
        ("run_utility_job_inner", "dispatch_utility_job"),
    ] {
        let mut calls = Calls { target, count: 0 };
        calls.visit_item_fn(&function(super::UTILITY_DISPATCH, caller));
        assert_eq!(calls.count, 1, "{caller} must execute the checked {target}");
    }
}

#[test]
fn dispatch_ast_ignores_comments_strings_nested_matches_and_guarded_arms() {
    let source = r#"async fn run_utility_job() {
        // JobType::Missing => {}
        let misleading = "JobType::Missing => {}";
        match job.job_type {
            JobType::First | JobType::Second => {
                match other { JobType::Missing => (), _ => () }
            },
            JobType::Guarded if false => (),
            #[cfg(any())] JobType::Inactive => (),
            _ => (),
        }
    }"#;
    assert_eq!(
        dispatch_variants(source, "run_utility_job"),
        BTreeSet::from(["First".into(), "Second".into()])
    );
    let missing = super::UTILITY_DISPATCH.replacen(
        "JobType::PromptRefine =>",
        "_removed_prompt_refine =>",
        1,
    );
    assert_ne!(missing, super::UTILITY_DISPATCH);
    assert!(!dispatch_variants(&missing, "dispatch_utility_job").contains("PromptRefine"));
}

fn capability_errors(contracts: &str, jobs_store: &str) -> Vec<String> {
    let jobs = enum_variants(contracts, "JobType");
    let capabilities = enum_variants(contracts, "WorkerCapability");
    let wires: BTreeSet<_> = capabilities.values().collect();
    let required = function(jobs_store, "required_capability");
    let matched = match required
        .block
        .stmts
        .last()
        .expect("required capability body")
    {
        syn::Stmt::Expr(Expr::Match(expr), _) if job_type_match(&expr.expr) => expr,
        _ => panic!("required_capability must match the job kind"),
    };
    let mut errors = Vec::new();
    // These jobs intentionally advertise another contract. Pin the AST mapping as well as the
    // vocabulary: changing a comment or keeping a removed target in a string cannot satisfy it.
    for (job, capability) in [
        ("ControlTraining", "LoraTrain"),
        ("DatasetSubjectMask", "ImageSegment"),
        ("DatasetBatchDescribe", "PromptRefine"),
        // SW-6061: a RefMod batch runs the `ref_mod_create` extraction per dataset.
        ("RefModBatchCreate", "RefModCreate"),
    ] {
        let arm = matched.arms.iter().find(|arm| {
            let mut variants = BTreeSet::new();
            pattern_variants(&arm.pat, "JobType", &mut variants);
            arm.guard.is_none() && variants.contains(job)
        });
        let target = format!("WorkerCapability :: {capability} . as_str ()");
        if !arm.is_some_and(|arm| arm.body.to_token_stream().to_string() == target) {
            errors.push(format!("{job} must explicitly require {capability}"));
        }
    }
    // SW-7083: a JoyCaption describe job (the guarded arm) requires the JoyCaption captioner.
    let joycaption_describe = matched.arms.iter().find(|arm| {
        let mut variants = BTreeSet::new();
        pattern_variants(&arm.pat, "JobType", &mut variants);
        arm.guard.is_some() && variants.contains("DatasetBatchDescribe")
    });
    if !joycaption_describe.is_some_and(|arm| {
        arm.body
            .to_token_stream()
            .to_string()
            .contains("WorkerCapability :: TrainingCaption . as_str ()")
    }) {
        errors.push("a JoyCaption DatasetBatchDescribe must require TrainingCaption".to_owned());
    }
    for (job, wire) in &jobs {
        if ![
            "ControlTraining",
            "DatasetSubjectMask",
            "DatasetBatchDescribe",
            "RefModBatchCreate",
            "VectorGenerate",
        ]
        .contains(&job.as_str())
            && !wires.contains(wire)
        {
            errors.push(format!(
                "{job} has no capability contract for its default {wire} route"
            ));
        }
    }
    #[derive(Default)]
    struct Referenced(BTreeSet<String>);
    impl<'ast> Visit<'ast> for Referenced {
        fn visit_path(&mut self, path: &'ast syn::Path) {
            let parts: Vec<_> = path.segments.iter().collect();
            if parts.len() == 2 && parts[0].ident == "WorkerCapability" {
                self.0.insert(parts[1].ident.to_string());
            }
            visit::visit_path(self, path);
        }
    }
    let mut references = Referenced::default();
    references.visit_item_fn(&required);
    for name in references.0 {
        if !capabilities.contains_key(&name) {
            errors.push(format!(
                "required_capability refers to missing capability {name}"
            ));
        }
    }
    for (job, expected) in [
        (
            "VectorGenerate",
            vec!["VectorImageToSvg", "VectorTextToSvg"],
        ),
        ("PersonDetect", vec!["PersonDetectPreview"]),
        ("PersonTrack", vec!["PersonTrackPreview"]),
        ("ModelDownload", vec!["AudioGenerate", "ImageGenerate"]),
    ] {
        let mut references = Referenced::default();
        for arm in &matched.arms {
            let mut variants = BTreeSet::new();
            pattern_variants(&arm.pat, "JobType", &mut variants);
            if variants.contains(job) {
                references.visit_expr(&arm.body);
            }
        }
        if references.0 != expected.into_iter().map(str::to_owned).collect() {
            errors.push(format!("{job}: exceptional capability aliases drifted"));
        }
    }
    for capability in [
        "VectorImageToSvg",
        "VectorTextToSvg",
        "PersonDetectPreview",
        "PersonTrackPreview",
    ] {
        if !capabilities.contains_key(capability) {
            errors.push(format!("missing exceptional capability {capability}"));
        }
    }
    errors
}

#[test]
fn job_and_capability_contracts_agree_without_changing_runtime_admission() {
    let jobs = include_str!("../../sceneworks-core/src/jobs_store.rs");
    assert_eq!(
        capability_errors(super::CONTRACTS, jobs),
        Vec::<String>::new()
    );
    let no_image = super::CONTRACTS.replacen(
        "ImageGenerate => \"image_generate\"",
        "ImageGenerate => \"new_unadvertised_kind\"",
        1,
    );
    assert!(!capability_errors(&no_image, jobs).is_empty());
    let wrong_alias = jobs.replacen(
        "JobType::ControlTraining => WorkerCapability::LoraTrain.as_str()",
        "JobType::ControlTraining => WorkerCapability::ImageGenerate.as_str()",
        1,
    );
    assert_ne!(wrong_alias, jobs);
    assert!(!capability_errors(super::CONTRACTS, &wrong_alias).is_empty());
}

fn rust_sources(dir: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap_or_else(|error| panic!("{}: {error}", dir.display()))
    {
        let path = entry.unwrap().path();
        if path.is_dir() {
            paths.extend(rust_sources(&path));
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            paths.push(path);
        }
    }
    paths.sort();
    paths
}

fn read_manifest(path: &Path) -> toml::Value {
    std::fs::read_to_string(path).unwrap().parse().unwrap()
}

fn dependency_tables(manifest: &toml::Value) -> Vec<&toml::value::Table> {
    let mut tables = Vec::new();
    for kind in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(table) = manifest.get(kind).and_then(toml::Value::as_table) {
            tables.push(table);
        }
    }
    if let Some(targets) = manifest.get("target").and_then(toml::Value::as_table) {
        for target in targets.values() {
            tables.extend(dependency_tables(target));
        }
    }
    tables
}

fn internal_edges(manifests: &[(String, toml::Value)]) -> BTreeSet<(String, String)> {
    let names: BTreeSet<_> = manifests.iter().map(|(name, _)| name.as_str()).collect();
    let mut edges = BTreeSet::new();
    for (name, manifest) in manifests {
        for deps in dependency_tables(manifest) {
            for (alias, value) in deps {
                let inherited;
                let value = if value.get("workspace").and_then(toml::Value::as_bool) == Some(true) {
                    inherited = read_manifest(&root().join("Cargo.toml"));
                    &inherited["workspace"]["dependencies"][alias]
                } else {
                    value
                };
                let dependency = value
                    .get("package")
                    .and_then(toml::Value::as_str)
                    .unwrap_or(alias);
                if names.contains(dependency) {
                    edges.insert((name.clone(), dependency.to_owned()));
                }
            }
        }
    }
    edges
}

fn workspace_manifests() -> Vec<(String, toml::Value)> {
    let root = root();
    let workspace = read_manifest(&root.join("Cargo.toml"));
    workspace["workspace"]["members"]
        .as_array()
        .unwrap()
        .iter()
        .map(|member| {
            let manifest = read_manifest(&root.join(member.as_str().unwrap()).join("Cargo.toml"));
            (
                manifest["package"]["name"].as_str().unwrap().to_owned(),
                manifest,
            )
        })
        .collect()
}

#[test]
fn cargo_dependency_direction_is_an_executable_graph_rule() {
    let expected: BTreeSet<(String, String)> = [
        ("sceneworks-core", "sceneworks-options"),
        ("sceneworks-desktop", "sceneworks-core"),
        ("sceneworks-rust-api", "sceneworks-core"),
        ("sceneworks-rust-api", "sceneworks-image-quality"),
        ("sceneworks-rust-api", "sceneworks-mcp"),
        ("sceneworks-rust-api", "sceneworks-worker"),
        ("sceneworks-rust-worker", "sceneworks-worker"),
        ("sceneworks-image-quality", "sceneworks-core"),
        ("sceneworks-mcp", "sceneworks-core"),
        ("sceneworks-memory-adapter", "sceneworks-core"),
        ("sceneworks-options-wasm", "sceneworks-options"),
        ("sceneworks-worker", "sceneworks-core"),
        ("sceneworks-worker", "sceneworks-image-quality"),
    ]
    .into_iter()
    .map(|(from, to)| (from.into(), to.into()))
    .collect();
    let mut manifests = workspace_manifests();
    assert_eq!(internal_edges(&manifests), expected, "internal crate edges changed: reconsider layering explicitly (including dev/build/target dependencies)");

    // SW-7065 / LANE-6: `sceneworks-rust-api -> sceneworks-worker` is strictly an optional
    // desktop-composition edge gated behind the `worker` feature (default on for desktop sidecars),
    // with ZERO `[dev-dependencies]` or `[build-dependencies]` edge so `--no-default-features`
    // resolves cleanly without `sceneworks-worker` or any inference/engine crate.
    let api_manifest = &manifests
        .iter()
        .find(|(name, _)| name == "sceneworks-rust-api")
        .expect("sceneworks-rust-api manifest")
        .1;
    assert_eq!(
        api_manifest["dependencies"]["sceneworks-worker"]["optional"].as_bool(),
        Some(true),
        "SW-7065 / LANE-6: sceneworks-worker must be an optional dependency of sceneworks-rust-api"
    );
    assert!(
        api_manifest
            .get("dev-dependencies")
            .and_then(|table| table.get("sceneworks-worker"))
            .is_none(),
        "SW-7065 / LANE-6: sceneworks-rust-api dev-dependencies must not depend on sceneworks-worker"
    );
    assert!(
        api_manifest
            .get("build-dependencies")
            .and_then(|table| table.get("sceneworks-worker"))
            .is_none(),
        "SW-7065 / LANE-6: sceneworks-rust-api build-dependencies must not depend on sceneworks-worker"
    );
    let api_features = api_manifest["features"].as_table().expect("api features");
    assert_eq!(
        api_features["default"].as_array().unwrap(),
        &[toml::Value::String("worker".into())],
        "SW-7065 / M7: default desktop composition enables `worker`"
    );
    assert_eq!(
        api_features["worker"].as_array().unwrap(),
        &[toml::Value::String("dep:sceneworks-worker".into())],
        "SW-7065 / LANE-6: `worker` feature activates optional `dep:sceneworks-worker`"
    );
    let backend_candle = api_features["backend-candle"].as_array().unwrap();
    assert!(
        backend_candle.contains(&toml::Value::String("worker".into()))
            && backend_candle.contains(&toml::Value::String("sceneworks-worker/backend-candle".into())),
        "SW-7065 / M7: `backend-candle` must compose `worker` and `sceneworks-worker/backend-candle`"
    );
    let worker_test_support = api_features["worker-test-support"].as_array().unwrap();
    assert!(
        worker_test_support.contains(&toml::Value::String("worker".into()))
            && worker_test_support
                .contains(&toml::Value::String("sceneworks-worker/test-support".into())),
        "SW-7065 / LANE-6: `worker-test-support` must compose `worker` and `sceneworks-worker/test-support`"
    );

    // Core consumes portable options and backend-neutral gen-core. A renamed, target-specific
    // dependency back to the worker is not: inspect Cargo's package field, not its alias.
    let core = manifests
        .iter_mut()
        .find(|(name, _)| name == "sceneworks-core")
        .unwrap();
    let target: toml::Value = "[target.'cfg(windows)'.dependencies]\ninnocent_alias = { package = \"sceneworks-worker\", path = \"../sceneworks-worker\" }".parse().unwrap();
    core.1
        .as_table_mut()
        .unwrap()
        .insert("target".into(), target["target"].clone());
    assert_ne!(internal_edges(&manifests), expected);
}

#[test]
fn common_dependencies_inherit_versions_and_preserve_platform_feature_boundaries() {
    let workspace = read_manifest(&root().join("Cargo.toml"));
    let common = &workspace["workspace"]["dependencies"];
    let mut users: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (name, manifest) in workspace_manifests() {
        for deps in dependency_tables(&manifest) {
            for (dependency, declaration) in deps {
                if declaration.get("path").is_none() && declaration.get("git").is_none() {
                    users
                        .entry(dependency.clone())
                        .or_default()
                        .insert(name.clone());
                }
                if common.get(dependency).is_some() {
                    assert_eq!(
                        declaration.get("workspace").and_then(toml::Value::as_bool),
                        Some(true),
                        "{name}: {dependency} must inherit its workspace version"
                    );
                    assert!(
                        declaration.get("version").is_none(),
                        "{name}: independent {dependency} version"
                    );
                }
            }
        }
        if name == "sceneworks-rust-api" {
            // F-180's original test-only premise does not describe catalog result materialization.
            // Preserve the RAII staging dependency used by that production handler.
            assert!(manifest["dependencies"].get("tempfile").is_some());
            assert!(manifest["dev-dependencies"].get("tempfile").is_none());
        }
        if name == "sceneworks-core" {
            assert!(
                manifest["dependencies"]["sceneworks-gen-core"]
                    .get("git")
                    .is_some(),
                "core legitimately consumes backend-neutral gen-core"
            );
            assert!(
                manifest["dependencies"]["sha2"].get("features").is_none(),
                "sha2/asm must stay target-specific"
            );
            assert_eq!(
                manifest["target"]
                    ["cfg(all(target_arch = \"aarch64\", target_vendor = \"apple\"))"]
                    ["dependencies"]["sha2"]["features"]
                    .as_array()
                    .unwrap(),
                &[toml::Value::String("asm".into())]
            );
        }
        if name == "sceneworks-worker" {
            assert!(
                manifest["dependencies"].get("candle-gen").is_none(),
                "REG-5: sceneworks-worker must not depend directly on candle-gen"
            );
            assert!(
                manifest["target"]["cfg(not(target_os = \"macos\"))"]["dependencies"]
                    .get("candle-gen")
                    .is_none(),
                "REG-5: sceneworks-worker must not depend directly on candle-gen under target deps"
            );
            let features = manifest["features"]["backend-candle"].as_array().unwrap();
            assert!(!features.contains(&toml::Value::String("dep:candle-gen".into())));
            assert!(features.contains(&toml::Value::String("dep:runtime-cuda".into())));
            assert_eq!(
                manifest["target"]["cfg(not(target_os = \"macos\"))"]["dependencies"]
                    ["runtime-cuda"]["optional"]
                    .as_bool(),
                Some(true)
            );
        }
    }
    for (dependency, members) in users {
        if members.len() > 1 {
            assert!(
                common.get(&dependency).is_some(),
                "{dependency} is shared by {members:?} but has no workspace-owned declaration"
            );
        }
    }
}

fn worker_paths(source: &str) -> BTreeSet<String> {
    fn imports(
        tree: &syn::UseTree,
        prefix: Vec<String>,
        aliases: &mut BTreeMap<String, Vec<String>>,
        paths: &mut BTreeSet<String>,
        pending: &mut Vec<(String, Vec<String>)>,
    ) {
        match tree {
            syn::UseTree::Path(path) => {
                let mut prefix = prefix;
                prefix.push(path.ident.to_string());
                imports(&path.tree, prefix, aliases, paths, pending);
            }
            syn::UseTree::Group(group) => {
                for tree in &group.items {
                    imports(tree, prefix.clone(), aliases, paths, pending);
                }
            }
            syn::UseTree::Name(name) => {
                let mut full = prefix;
                if name.ident != "self" {
                    full.push(name.ident.to_string());
                }
                if full.first().is_some_and(|name| name == "sceneworks_worker") {
                    paths.insert(full.join("::"));
                    let binding = if name.ident == "self" {
                        full.last().unwrap().clone()
                    } else {
                        name.ident.to_string()
                    };
                    aliases.insert(binding, full);
                } else {
                    let binding = if name.ident == "self" {
                        full.last().cloned().unwrap_or_else(|| "self".into())
                    } else {
                        name.ident.to_string()
                    };
                    pending.push((binding, full));
                }
            }
            syn::UseTree::Rename(rename) => {
                let mut full = prefix;
                if rename.ident != "self" {
                    full.push(rename.ident.to_string());
                }
                if full.first().is_some_and(|name| name == "sceneworks_worker") {
                    paths.insert(full.join("::"));
                    aliases.insert(rename.rename.to_string(), full);
                } else {
                    pending.push((rename.rename.to_string(), full));
                }
            }
            syn::UseTree::Glob(_) => {
                if prefix
                    .first()
                    .is_some_and(|name| name == "sceneworks_worker")
                {
                    paths.insert(format!("{}::*", prefix.join("::")));
                } else {
                    pending.push(("*".into(), prefix));
                }
            }
        }
    }
    #[derive(Default)]
    struct Imports {
        aliases: BTreeMap<String, Vec<String>>,
        paths: BTreeSet<String>,
        pending: Vec<(String, Vec<String>)>,
    }
    impl<'ast> Visit<'ast> for Imports {
        fn visit_item_use(&mut self, item: &'ast syn::ItemUse) {
            imports(
                &item.tree,
                Vec::new(),
                &mut self.aliases,
                &mut self.paths,
                &mut self.pending,
            );
        }
        fn visit_item_extern_crate(&mut self, item: &'ast syn::ItemExternCrate) {
            if item.ident == "sceneworks_worker" {
                let alias = item
                    .rename
                    .as_ref()
                    .map(|(_, alias)| alias)
                    .unwrap_or(&item.ident);
                self.aliases
                    .insert(alias.to_string(), vec!["sceneworks_worker".into()]);
                self.paths.insert("sceneworks_worker".into());
            }
        }
    }
    // Walk syntax tokens too: syn deliberately treats json!, format!, etc. as opaque. A worker
    // call inside such a macro must be guarded just like an ordinary ExprPath. Rust's token tree
    // keeps comments out, literals opaque and nested groups explicit; no substring matching.
    fn tokens(
        stream: proc_macro2::TokenStream,
        aliases: &BTreeMap<String, Vec<String>>,
        paths: &mut BTreeSet<String>,
    ) {
        use proc_macro2::TokenTree;
        let trees: Vec<_> = stream.into_iter().collect();
        let mut index = 0;
        while index < trees.len() {
            if let TokenTree::Group(group) = &trees[index] {
                tokens(group.stream(), aliases, paths);
            }
            if let TokenTree::Ident(ident) = &trees[index] {
                let name = ident.to_string();
                let mut full = if name == "sceneworks_worker" {
                    vec![name]
                } else {
                    aliases.get(&name).cloned().unwrap_or_default()
                };
                if !full.is_empty() {
                    let mut end = index;
                    while end + 3 < trees.len() {
                        match (&trees[end + 1], &trees[end + 2], &trees[end + 3]) {
                            (
                                TokenTree::Punct(a),
                                TokenTree::Punct(b),
                                TokenTree::Ident(segment),
                            ) if a.as_char() == ':' && b.as_char() == ':' => {
                                full.push(segment.to_string());
                                end += 3;
                            }
                            _ => break,
                        }
                    }
                    if end > index {
                        paths.insert(full.join("::"));
                    }
                    index = end;
                }
            }
            index += 1;
        }
    }
    let file = parse(source);
    let mut imports = Imports::default();
    imports.visit_file(&file);
    // Resolve re-exports/chained aliases to the same worker owner. Otherwise
    // `use self::restore as rebound; rebound::new_api()` would bypass the boundary.
    loop {
        let before = imports.aliases.len();
        for (binding, path) in &imports.pending {
            let path = path
                .iter()
                .skip_while(|segment| ["self", "super", "crate"].contains(&segment.as_str()))
                .collect::<Vec<_>>();
            let Some(first) = path.first() else { continue };
            let Some(mut expanded) = imports.aliases.get(first.as_str()).cloned() else {
                continue;
            };
            expanded.extend(path.into_iter().skip(1).cloned());
            if binding == "*" {
                imports.paths.insert(format!("{}::*", expanded.join("::")));
            } else {
                imports.paths.insert(expanded.join("::"));
                imports.aliases.entry(binding.clone()).or_insert(expanded);
            }
        }
        if imports.aliases.len() == before {
            break;
        }
    }
    tokens(
        file.into_token_stream(),
        &imports.aliases,
        &mut imports.paths,
    );
    imports.paths
}

#[test]
fn api_uses_only_reviewed_worker_entry_points() {
    let root = root();
    let mut actual = BTreeSet::new();
    for path in rust_sources(&root.join("apps/rust-api/src")) {
        let source = std::fs::read_to_string(&path).unwrap();
        let display = path
            .strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        for dependency in worker_paths(&source) {
            actual.insert(format!("{display} {dependency}"));
        }
    }
    let expected: BTreeSet<_> = include_str!("../tests/architecture/api_worker_paths.txt")
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(str::to_owned)
        .collect();
    assert!(
        !actual.is_empty(),
        "API must exercise its reviewed worker embedding boundary"
    );
    let added: Vec<_> = actual.difference(&expected).collect();
    let removed: Vec<_> = expected.difference(&actual).collect();
    assert!(added.is_empty() && removed.is_empty(), "API/worker boundary changed: new={added:?}; stale={removed:?}. Review shared ownership before updating the explicit entry-point inventory.");
}

#[test]
fn api_boundary_guard_tracks_aliases_and_macro_calls_but_ignores_prose() {
    let source = r#"
        // sceneworks_worker::comment_only();
        use sceneworks_worker::iris_restore as restore;
        use self::restore as rebound;
        fn call() {
            let prose = "sceneworks_worker::string_only()";
            json!({"result": rebound::new_private_api()});
            sceneworks_worker::new_unreviewed_entry();
        }
    "#;
    assert_eq!(
        worker_paths(source),
        BTreeSet::from([
            "sceneworks_worker::iris_restore".into(),
            "sceneworks_worker::iris_restore::new_private_api".into(),
            "sceneworks_worker::new_unreviewed_entry".into(),
        ])
    );
}

fn cfg_meta(meta: &syn::Meta, mac: bool, candle: bool, test: bool) -> Option<bool> {
    use syn::Meta;
    match meta {
        Meta::Path(path) if path.is_ident("native_lane") => Some(mac || candle),
        Meta::Path(path) if path.is_ident("test") => Some(test),
        Meta::NameValue(pair) => {
            let Expr::Lit(lit) = &pair.value else {
                return None;
            };
            let syn::Lit::Str(value) = &lit.lit else {
                return None;
            };
            if pair.path.is_ident("target_os") && value.value() == "macos" {
                Some(mac)
            } else if pair.path.is_ident("feature") && value.value() == "backend-candle" {
                Some(candle)
            } else {
                None
            }
        }
        Meta::List(list) => {
            let args = list
                .parse_args_with(
                    syn::punctuated::Punctuated::<syn::Meta, Token![,]>::parse_terminated,
                )
                .ok()?;
            let values = args
                .iter()
                .map(|arg| cfg_meta(arg, mac, candle, test))
                .collect::<Option<Vec<_>>>()?;
            if list.path.is_ident("any") {
                Some(values.iter().any(|value| *value))
            } else if list.path.is_ident("all") {
                Some(values.iter().all(|value| *value))
            } else if list.path.is_ident("not") && values.len() == 1 {
                Some(!values[0])
            } else {
                None
            }
        }
        _ => None,
    }
}

fn native_alias_copies(meta: &syn::Meta) -> usize {
    fn canonical(meta: &syn::Meta) -> bool {
        match meta {
            syn::Meta::Path(path) => path.is_ident("native_lane"),
            syn::Meta::List(list) => {
                let Ok(args) = list.parse_args_with(
                    syn::punctuated::Punctuated::<syn::Meta, Token![,]>::parse_terminated,
                ) else {
                    return false;
                };
                if list.path.is_ident("not") && args.len() == 1 {
                    return canonical(&args[0]);
                }
                list.path.is_ident("any")
                    && args.len() == 2
                    && args.iter().any(
                        |arg| matches!(arg, syn::Meta::Path(path) if path.is_ident("native_lane")),
                    )
                    && args
                        .iter()
                        .any(|arg| matches!(arg, syn::Meta::Path(path) if path.is_ident("test")))
            }
            _ => false,
        }
    }
    let equivalent = |inverse: bool, include_test: bool| {
        [false, true].into_iter().all(|mac| {
            [false, true].into_iter().all(|candle| {
                [false, true].into_iter().all(|test| {
                    cfg_meta(meta, mac, candle, test)
                        == Some((mac || candle || (include_test && test)) != inverse)
                })
            })
        })
    };
    if !canonical(meta)
        && [false, true].into_iter().any(|inverse| {
            [false, true]
                .into_iter()
                .any(|include_test| equivalent(inverse, include_test))
        })
    {
        return 1;
    }
    if let syn::Meta::List(list) = meta {
        if let Ok(args) = list
            .parse_args_with(syn::punctuated::Punctuated::<syn::Meta, Token![,]>::parse_terminated)
        {
            return args.iter().map(native_alias_copies).sum();
        }
    }
    0
}

#[test]
fn cfg_rules_use_the_checked_native_alias_and_keep_helpers_in_their_lanes() {
    struct Attributes {
        copies: usize,
        inverse_dead: usize,
    }
    impl<'ast> Visit<'ast> for Attributes {
        fn visit_attribute(&mut self, attr: &'ast syn::Attribute) {
            if attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr") {
                let copies = native_alias_copies(&attr.meta);
                if copies > 0 {
                    eprintln!("expanded native cfg: {}", attr.to_token_stream());
                }
                self.copies += copies;
            }
            if attr.path().is_ident("cfg_attr") {
                let args = attr
                    .parse_args_with(
                        syn::punctuated::Punctuated::<syn::Meta, Token![,]>::parse_terminated,
                    )
                    .unwrap();
                if args.iter().skip(1).any(|meta| matches!(meta, syn::Meta::List(list) if list.path.is_ident("allow") && list.tokens.to_string().split_whitespace().any(|token| token == "dead_code"))) {
                    self.inverse_dead += 1;
                }
            }
        }
    }
    let worker = Path::new(env!("CARGO_MANIFEST_DIR"));
    let scoped = [
        "video_jobs/seedvr2.rs",
        "video_admission.rs",
        "image_jobs/stream.rs",
        "image_jobs/strict_control.rs",
        "image_jobs/geometry.rs",
        "image_jobs/routing.rs",
        "image_jobs/artifact_resolution.rs",
        "image_jobs/quantization.rs",
        "image_jobs/load_spec.rs",
        "image_jobs/adapters.rs",
        "image_jobs/load_policy.rs",
        "image_jobs/memory.rs",
        "image_jobs/sampling.rs",
        "image_jobs/conditioning.rs",
        "image_jobs/render.rs",
        "image_jobs/mlx.rs",
        "image_jobs/candle.rs",
        "image_jobs/metrics.rs",
        "image_jobs/events.rs",
        "image_decode.rs",
    ];
    for path in rust_sources(&worker.join("src")) {
        let mut attributes = Attributes {
            copies: 0,
            inverse_dead: 0,
        };
        attributes.visit_file(&parse(&std::fs::read_to_string(&path).unwrap()));
        assert_eq!(
            attributes.copies,
            0,
            "{} duplicates the native-lane predicate",
            path.display()
        );
        if scoped
            .iter()
            .any(|relative| path == worker.join("src").join(relative))
        {
            assert_eq!(
                attributes.inverse_dead,
                0,
                "{} suppresses lane-dependent dead code instead of gating its callers/items",
                path.display()
            );
        }
    }
    for source in [
        "#[cfg(any(test, target_os = \"macos\", feature = \"backend-candle\"))] fn copy() {}",
        "#[cfg(all(not(target_os = \"macos\"), not(feature = \"backend-candle\")))] fn copy() {}",
        "#[cfg(any(target_os = \"macos\", feature = \"backend-candle\"))] fn copy() {}",
        "#[cfg(any(test, any(target_os = \"macos\", all(not(target_os = \"macos\"), feature = \"backend-candle\"))))] fn copy() {}",
    ] {
        let mut attributes = Attributes { copies: 0, inverse_dead: 0 };
        attributes.visit_file(&parse(source));
        assert_eq!(attributes.copies, 1, "new predicate copies must fail even when nested under test");
    }
}

#[allow(dead_code)] // build.rs main is not invoked by these non-inference contract tests.
#[path = "../build.rs"]
mod worker_build_script;

#[test]
fn build_script_alias_matches_the_full_platform_feature_truth_table() {
    for os in ["macos", "windows", "linux", "freebsd"] {
        for candle in [false, true] {
            assert_eq!(
                worker_build_script::native_lane(os, candle),
                os == "macos" || candle,
                "{os} candle={candle}"
            );
        }
    }
    assert_eq!(
        cfg!(native_lane),
        cfg!(any(target_os = "macos", feature = "backend-candle")),
        "Cargo must actually emit the alias for this compilation"
    );
}

#[test]
fn native_stream_helper_and_training_hash_import_follow_their_callers() {
    let image = parse(include_str!("image_jobs.rs"));
    let module_attrs = |name: &str| {
        image
            .items
            .iter()
            .find_map(|item| match item {
                Item::Mod(item) if item.ident == name => Some(&item.attrs),
                _ => None,
            })
            .expect("actual native image module exists")
    };
    let stream = module_attrs("stream");
    let mlx_module = module_attrs("mlx");
    let candle_module = module_attrs("candle");
    let helper = function(
        include_str!("image_jobs/stream.rs"),
        "drive_gen_items_scored_reported",
    );
    let mac_caller = function(include_str!("image_jobs/mlx.rs"), "generate_stream_using");
    let candle_caller = function(
        include_str!("image_jobs/candle.rs"),
        "generate_candle_registry_stream_using",
    );
    for caller in [&mac_caller, &candle_caller] {
        assert!(
            caller
                .block
                .to_token_stream()
                .to_string()
                .contains("drive_gen_items_scored_reported"),
            "the actual shared-helper call must remain in {}",
            caller.sig.ident
        );
    }
    let training = parse(include_str!("training_jobs.rs"));
    let hash_import = training.items.iter().find_map(|item| match item {
        Item::Use(item) if matches!(&item.tree, syn::UseTree::Path(path) if path.ident == "sha2") => Some(item),
        _ => None,
    }).expect("training SHA-256 import exists");
    let portable_test = training
        .items
        .iter()
        .find_map(|item| {
            let Item::Mod(module) = item else {
                return None;
            };
            if module.ident != "tests" {
                return None;
            }
            module
                .content
                .as_ref()?
                .1
                .iter()
                .find_map(|item| match item {
                    Item::Fn(item)
                        if item.sig.ident
                            == "ltx_prepared_bundle_path_is_resolved_under_the_dataset_root" =>
                    {
                        Some(item)
                    }
                    _ => None,
                })
        })
        .expect("portable prepared-bundle byte fixture exists");
    assert!(portable_test
        .block
        .to_token_stream()
        .to_string()
        .contains("Sha256 :: digest"));
    let enabled = |attrs: &[syn::Attribute], mac, candle, test| {
        attrs
            .iter()
            .filter(|attr| attr.path().is_ident("cfg"))
            .all(|attr| {
                cfg_meta(&attr.parse_args::<syn::Meta>().unwrap(), mac, candle, test)
                    .expect("known platform/test predicate")
            })
    };
    for mac in [false, true] {
        for candle in [false, true] {
            for test in [false, true] {
                let native =
                    worker_build_script::native_lane(if mac { "macos" } else { "linux" }, candle);
                let context = format!("mac={mac} candle={candle} test={test}");
                assert_eq!(
                    enabled(stream, mac, candle, test),
                    native,
                    "stream include: {context}"
                );
                assert_eq!(
                    enabled(candle_module, mac, candle, test),
                    native,
                    "Candle owner module boundary: {context}"
                );
                assert_eq!(
                    enabled(mlx_module, mac, candle, test),
                    native,
                    "MLX owner module boundary: {context}"
                );
                assert_eq!(
                    enabled(stream, mac, candle, test) && enabled(&helper.attrs, mac, candle, test),
                    native,
                    "shared scored/report helper must exist for every native caller: {context}"
                );
                assert_eq!(
                    enabled(mlx_module, mac, candle, test)
                        && enabled(&mac_caller.attrs, mac, candle, test),
                    mac,
                    "MLX eligibility unchanged: {context}"
                );
                assert_eq!(
                    enabled(candle_module, mac, candle, test)
                        && enabled(&candle_caller.attrs, mac, candle, test),
                    !mac && candle,
                    "Candle eligibility unchanged: {context}"
                );
                // SW-7065 moved the Flux3 witness (which hashed config bytes) to
                // `sceneworks_core::training_engine`, so `training_jobs.rs` now uses `Sha256`
                // strictly in `#[cfg(test)]`.
                assert_eq!(
                    enabled(&hash_import.attrs, mac, candle, test),
                    test,
                    "SHA-256 in training_jobs.rs is needed by tests only: {context}"
                );
                assert!(
                    enabled(&portable_test.attrs, mac, candle, test),
                    "portable byte-fixture test remains portable"
                );
            }
        }
    }
}

fn helper_fingerprint(function: &syn::ItemFn) -> String {
    #[derive(Default)]
    struct Bindings(BTreeMap<String, String>);
    impl<'ast> Visit<'ast> for Bindings {
        fn visit_pat_ident(&mut self, pat: &'ast syn::PatIdent) {
            let next = format!("binding_{}", self.0.len());
            self.0.entry(pat.ident.to_string()).or_insert(next);
            visit::visit_pat_ident(self, pat);
        }
    }
    fn normalize(
        tokens: proc_macro2::TokenStream,
        bindings: &BTreeMap<String, String>,
    ) -> proc_macro2::TokenStream {
        use proc_macro2::TokenTree;
        tokens
            .into_iter()
            .map(|token| match token {
                TokenTree::Ident(ident) => bindings
                    .get(&ident.to_string())
                    .map_or(TokenTree::Ident(ident.clone()), |name| {
                        TokenTree::Ident(proc_macro2::Ident::new(name, ident.span()))
                    }),
                TokenTree::Group(group) => TokenTree::Group(proc_macro2::Group::new(
                    group.delimiter(),
                    normalize(group.stream(), bindings),
                )),
                token => token,
            })
            .collect()
    }
    let mut bindings = Bindings::default();
    bindings.visit_signature(&function.sig);
    bindings.visit_block(&function.block);
    normalize(function.block.to_token_stream(), &bindings.0).to_string()
}

// This inventory must shrink when another tracked consolidation removes a copy. Reintroducing
// it at the old path must then fail just like a copy in a new file.
const LEGACY_HELPER_COPIES: &[(&str, &str)] = &[("apps/desktop/src/settings.rs", "normalize_host")];

#[test]
fn new_copies_of_shared_core_helpers_are_rejected_even_when_renamed() {
    // Each implementation has a shared core owner; compatibility wrappers delegate there.
    let canonical = [
        ("crates/sceneworks-core/src/process.rs", "pid_alive_u32"),
        (
            "crates/sceneworks-core/src/model_artifacts/artifact_selection.rs",
            "safe_download_dir",
        ),
        (
            "crates/sceneworks-core/src/model_artifacts/artifact_selection.rs",
            "pattern_matches",
        ),
        (
            "crates/sceneworks-core/src/model_artifacts/artifact_selection.rs",
            "allow_pattern_matches",
        ),
        ("crates/sceneworks-core/src/display_util.rs", "format_bytes"),
        ("crates/sceneworks-core/src/display_util.rs", "quote_path"),
        (
            "crates/sceneworks-options/src/payload_util.rs",
            "json_size_to_u64",
        ),
        ("crates/sceneworks-core/src/env_util.rs", "env_string"),
        (
            "crates/sceneworks-core/src/env_util.rs",
            "env_trimmed_string",
        ),
        ("crates/sceneworks-core/src/env_util.rs", "env_path_or"),
        ("crates/sceneworks-core/src/time.rs", "utc_now"),
        ("crates/sceneworks-core/src/time.rs", "civil_from_days"),
        ("crates/sceneworks-options/src/ids.rs", "is_safe_id"),
        (
            "crates/sceneworks-options/src/ids.rs",
            "is_safe_id_with_max",
        ),
        (
            "crates/sceneworks-core/src/safe_path.rs",
            "portable_relative_path_parts",
        ),
        (
            "crates/sceneworks-core/src/safe_path.rs",
            "relative_normal_components",
        ),
        (
            "crates/sceneworks-core/src/safe_path.rs",
            "path_normal_components",
        ),
        (
            "crates/sceneworks-core/src/safe_path.rs",
            "is_link_or_reparse_point",
        ),
        ("crates/sceneworks-core/src/safe_path.rs", "confine_under"),
        (
            "crates/sceneworks-core/src/safe_path.rs",
            "resolve_local_file",
        ),
        (
            "crates/sceneworks-core/src/safe_path.rs",
            "is_safe_media_path",
        ),
        (
            "crates/sceneworks-core/src/file_lock.rs",
            "open_regular_lock_file",
        ),
        ("crates/sceneworks-core/src/slug.rs", "slugify"),
        ("crates/sceneworks-core/src/slug.rs", "slugify_with"),
        (
            "crates/sceneworks-core/src/api_control.rs",
            "post_json_with_client",
        ),
        ("crates/sceneworks-core/src/safetensors.rs", "read_header"),
        (
            "crates/sceneworks-core/src/safetensors.rs",
            "read_file_header",
        ),
        ("crates/sceneworks-core/src/safetensors.rs", "dtype_bits"),
        (
            "crates/sceneworks-core/src/builtin_manifests.rs",
            "builtin_manifest",
        ),
        ("crates/sceneworks-core/src/fsutil.rs", "write_atomic"),
        ("crates/sceneworks-core/src/fsutil.rs", "write_atomic_with"),
        (
            "crates/sceneworks-core/src/fsutil.rs",
            "atomic_create_supported",
        ),
        (
            "crates/sceneworks-core/src/fsutil.rs",
            "write_new_unpublished_with",
        ),
        (
            "crates/sceneworks-core/src/fsutil.rs",
            "payload_entry_metadata",
        ),
        (
            "crates/sceneworks-core/src/fsutil.rs",
            "sync_parent_directory",
        ),
        (
            "crates/sceneworks-core/src/media_process.rs",
            "ffmpeg_program",
        ),
        (
            "crates/sceneworks-core/src/media_process.rs",
            "resolve_ffmpeg_program",
        ),
        (
            "crates/sceneworks-core/src/media_process.rs",
            "bounded_tail",
        ),
        ("crates/sceneworks-core/src/media_process.rs", "run_command"),
        (
            "crates/sceneworks-core/src/image_decode.rs",
            "decode_image_any",
        ),
        (
            "crates/sceneworks-core/src/image_decode.rs",
            "decode_image_bytes_any",
        ),
        (
            "crates/sceneworks-core/src/image_decode.rs",
            "decode_image_with",
        ),
        (
            "crates/sceneworks-core/src/image_decode.rs",
            "decode_image_bounded",
        ),
        (
            "crates/sceneworks-core/src/media_convert.rs",
            "ingest_image",
        ),
        (
            "crates/sceneworks-core/src/media_convert.rs",
            "ingest_image_with_naming",
        ),
        (
            "crates/sceneworks-core/src/slug.rs",
            "slugify_worker_id_part",
        ),
        ("crates/sceneworks-core/src/hashing.rs", "hex"),
        ("crates/sceneworks-core/src/hashing.rs", "hex_prefix"),
        ("crates/sceneworks-core/src/hashing.rs", "sha256_bytes"),
        ("crates/sceneworks-core/src/process.rs", "pid_alive"),
        (
            "crates/sceneworks-core/src/contracts.rs",
            "is_raster_image_asset",
        ),
        (
            "crates/sceneworks-core/src/hashing.rs",
            "update_sha256_with",
        ),
        ("crates/sceneworks-core/src/hashing.rs", "update_sha256"),
        (
            "crates/sceneworks-core/src/hashing.rs",
            "sha256_reader_with",
        ),
        (
            "crates/sceneworks-core/src/hashing.rs",
            "try_sha256_reader_with",
        ),
        ("crates/sceneworks-core/src/hashing.rs", "sha256_reader"),
        (
            "crates/sceneworks-core/src/hashing.rs",
            "sha256_reader_retry",
        ),
        ("crates/sceneworks-core/src/hashing.rs", "sha256_file"),
        ("crates/sceneworks-core/src/hashing.rs", "random_hex"),
        (
            "crates/sceneworks-core/src/hf_home.rs",
            "safe_repo_dir_name",
        ),
        (
            "crates/sceneworks-core/src/lora_url.rs",
            "safe_lora_filename",
        ),
        (
            "crates/sceneworks-core/src/video_request.rs",
            "ltx_frame_count",
        ),
        (
            "crates/sceneworks-core/src/credentials.rs",
            "normalize_host",
        ),
        (
            "crates/sceneworks-core/src/credentials.rs",
            "normalize_scheme",
        ),
    ];
    let root = root();
    let helpers: Vec<_> = canonical
        .into_iter()
        .map(|(path, name)| {
            let item = function(&std::fs::read_to_string(root.join(path)).unwrap(), name);
            (path, name, helper_fingerprint(&item))
        })
        .collect();
    struct Functions(Vec<syn::ItemFn>);
    impl<'ast> Visit<'ast> for Functions {
        fn visit_item_fn(&mut self, function: &'ast syn::ItemFn) {
            self.0.push(function.clone());
            visit::visit_item_fn(self, function);
        }
        fn visit_impl_item_fn(&mut self, function: &'ast syn::ImplItemFn) {
            self.0.push(syn::ItemFn {
                attrs: function.attrs.clone(),
                vis: function.vis.clone(),
                sig: function.sig.clone(),
                block: Box::new(function.block.clone()),
            });
            visit::visit_impl_item_fn(self, function);
        }
        fn visit_trait_item_fn(&mut self, function: &'ast syn::TraitItemFn) {
            if let Some(block) = &function.default {
                self.0.push(syn::ItemFn {
                    attrs: function.attrs.clone(),
                    vis: syn::Visibility::Inherited,
                    sig: function.sig.clone(),
                    block: Box::new(block.clone()),
                });
            }
            visit::visit_trait_item_fn(self, function);
        }
    }
    fn delegates_to_core(function: &syn::ItemFn, name: &str, in_core: bool) -> bool {
        // The async file adapter owns heartbeat/load progress around one blocking core call.
        // It may not quietly grow a local streaming implementation again.
        if function.sig.asyncness.is_some() && name == "sha256_file" {
            #[derive(Default)]
            struct HashAdapter {
                core: usize,
                spawn: usize,
                heartbeat: usize,
                loops: bool,
            }
            impl<'ast> Visit<'ast> for HashAdapter {
                fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
                    if let Expr::Path(target) = call.func.as_ref() {
                        let path = target.path.to_token_stream().to_string();
                        match path.as_str() {
                            "sceneworks_core :: hashing :: sha256_file" => self.core += 1,
                            "crate :: load_progress :: spawn_blocking" => self.spawn += 1,
                            "heartbeat_while_blocking" => self.heartbeat += 1,
                            _ => {}
                        }
                    }
                    visit::visit_expr_call(self, call);
                }
                fn visit_expr_for_loop(&mut self, node: &'ast syn::ExprForLoop) {
                    self.loops = true;
                    visit::visit_expr_for_loop(self, node);
                }
                fn visit_expr_while(&mut self, node: &'ast syn::ExprWhile) {
                    self.loops = true;
                    visit::visit_expr_while(self, node);
                }
                fn visit_expr_loop(&mut self, node: &'ast syn::ExprLoop) {
                    self.loops = true;
                    visit::visit_expr_loop(self, node);
                }
            }
            let mut adapter = HashAdapter::default();
            adapter.visit_block(&function.block);
            return adapter.core == 1
                && adapter.spawn == 1
                && adapter.heartbeat == 1
                && !adapter.loops;
        }
        if function.sig.asyncness.is_some() && name == "sync_parent_directory" {
            // A checked-in blocking adapter owns join/error conversion, while core owns all I/O.
            // Match its complete body, including the spawn boundary; extra I/O or loops fail.
            let expected: syn::ItemFn = syn::parse_quote! {
                async fn sync_parent_directory(path: &Path) -> WorkerResult<()> {
                    let path = path.to_path_buf();
                    crate::load_progress::spawn_blocking(move || -> WorkerResult<()> {
                        Ok(sceneworks_core::fsutil::sync_parent_directory(&path)?)
                    })
                    .await
                    .map_err(|error| task_join_error("download directory sync", error))?
                }
            };
            return helper_fingerprint(function) == helper_fingerprint(&expected);
        }
        let expression = match function.block.stmts.as_slice() {
            [syn::Stmt::Expr(expression, _)] => expression,
            [syn::Stmt::Local(local)]
                if name == "sync_parent_directory" && matches!(local.pat, syn::Pat::Wild(_)) =>
            {
                let Some(initializer) = &local.init else {
                    return false;
                };
                initializer.expr.as_ref()
            }
            _ => return false,
        };
        let expression = if let Expr::Return(returned) = expression {
            let Some(value) = &returned.expr else {
                return false;
            };
            value.as_ref()
        } else {
            expression
        };
        // Domain error adaptation does not duplicate the shared implementation.
        let expression = if let Expr::MethodCall(call) = expression {
            if call.method != "map_err" {
                return false;
            }
            call.receiver.as_ref()
        } else {
            expression
        };
        let Expr::Call(call) = expression else {
            return false;
        };
        let Expr::Path(target) = call.func.as_ref() else {
            return false;
        };
        let store_atomic_facade = in_core
            && name == "write_atomic"
            && target.path.to_token_stream().to_string() == "crate :: store_util :: atomic_write";
        (store_atomic_facade
            || target
                .path
                .segments
                .last()
                .is_some_and(|segment| segment.ident == name))
            && target.path.segments.first().is_some_and(|segment| {
                segment.ident == "sceneworks_core" || (in_core && segment.ident == "crate")
            })
    }
    let mut copies = Vec::new();
    let mut legacy_found = BTreeSet::new();
    let mut canonical_seen: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for member in read_manifest(&root.join("Cargo.toml"))["workspace"]["members"]
        .as_array()
        .unwrap()
    {
        for path in rust_sources(&root.join(member.as_str().unwrap()).join("src")) {
            let display = path
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let mut functions = Functions(Vec::new());
            functions.visit_file(&parse(&std::fs::read_to_string(&path).unwrap()));
            for item in functions.0 {
                let fingerprint = helper_fingerprint(&item);
                for (owner, name, body) in &helpers {
                    let legacy = LEGACY_HELPER_COPIES.contains(&(display.as_str(), *name))
                        && item.sig.ident == *name;
                    if legacy && fingerprint == *body {
                        legacy_found.insert((display.clone(), (*name).to_owned()));
                    }
                    let canonical = display == *owner && item.sig.ident == *name;
                    if canonical {
                        *canonical_seen.entry((owner, name)).or_default() += 1;
                    }
                    let forwarder = delegates_to_core(
                        &item,
                        name,
                        display.starts_with("crates/sceneworks-core/"),
                    );
                    if !canonical
                        && !legacy
                        && (fingerprint == *body || (item.sig.ident == *name && !forwarder))
                    {
                        copies.push(format!(
                            "{display}::{} copies {owner}::{name}",
                            item.sig.ident
                        ));
                    }
                }
            }
        }
    }
    assert!(copies.is_empty(), "new helper copies: {copies:?}");
    for (owner, name, _) in &helpers {
        assert_eq!(canonical_seen.get(&(*owner, *name)), Some(&1), "{owner}::{name} must have exactly one definition, including nested functions and associated methods");
    }
    let recorded_legacy = LEGACY_HELPER_COPIES
        .iter()
        .map(|(path, name)| ((*path).to_owned(), (*name).to_owned()))
        .collect();
    assert_eq!(legacy_found, recorded_legacy, "a recorded helper copy was removed or changed; delete its legacy exception so the old location cannot silently absorb a future copy");
    let source = function(
        &std::fs::read_to_string(root.join(helpers[0].0)).unwrap(),
        helpers[0].1,
    );
    let renamed = source
        .to_token_stream()
        .to_string()
        .replace("safe_download_dir", "innocent_new_helper")
        .replace("value", "input")
        .replace("output", "result");
    let renamed: syn::ItemFn = syn::parse_str(&renamed).unwrap();
    assert_eq!(
        helper_fingerprint(&source),
        helper_fingerprint(&renamed),
        "renaming the function and bindings cannot hide a helper copy"
    );
    let forwarding: syn::ItemFn = syn::parse_quote! {
        pub fn safe_download_dir(value: &str) -> String {
            sceneworks_core::model_artifacts::safe_download_dir(value)
        }
    };
    assert!(
        delegates_to_core(&forwarding, "safe_download_dir", false),
        "a compatibility delegate is not a helper implementation copy"
    );
    let adapter = function(
        &std::fs::read_to_string(root.join("crates/sceneworks-worker/src/downloads.rs")).unwrap(),
        "sha256_file",
    );
    assert!(delegates_to_core(&adapter, "sha256_file", false));
    let mut copied_stream = adapter.clone();
    copied_stream.block.stmts.insert(
        0,
        syn::parse_quote! { for byte in bytes { consume(byte); } },
    );
    assert!(
        !delegates_to_core(&copied_stream, "sha256_file", false),
        "a lifecycle wrapper cannot contain a copied streaming loop"
    );
    let mapped: syn::ItemFn = syn::parse_quote! {
        fn random_hex(bytes: usize) -> Result<String, Error> {
            crate::hashing::random_hex(bytes).map_err(Error::from)
        }
    };
    assert!(delegates_to_core(&mapped, "random_hex", true));
    let sync_adapter = function(
        &std::fs::read_to_string(root.join("crates/sceneworks-worker/src/downloads.rs")).unwrap(),
        "sync_parent_directory",
    );
    assert!(delegates_to_core(
        &sync_adapter,
        "sync_parent_directory",
        false
    ));
    let mut extra_io = sync_adapter.clone();
    extra_io.block.stmts.insert(
        0,
        syn::parse_quote! { std::fs::write(path, b"unexpected")?; },
    );
    assert!(
        !delegates_to_core(&extra_io, "sync_parent_directory", false),
        "a blocking adapter cannot hide additional file I/O"
    );
    let best_effort: syn::ItemFn = syn::parse_quote! {
        fn sync_parent_directory(path: &Path) { let _ = sceneworks_core::fsutil::sync_parent_directory(path); }
    };
    assert!(delegates_to_core(
        &best_effort,
        "sync_parent_directory",
        false
    ));
    let store_facade: syn::ItemFn = syn::parse_quote! {
        fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), Error> {
            crate::store_util::atomic_write(path, bytes).map_err(Error::from)
        }
    };
    assert!(delegates_to_core(&store_facade, "write_atomic", true));
    let mut associated = Functions(Vec::new());
    associated.visit_file(&parse(&format!(
        "struct NewOwner; impl NewOwner {{ {} }}",
        renamed.to_token_stream()
    )));
    assert_eq!(associated.0.len(), 1);
    assert_eq!(
        helper_fingerprint(&source),
        helper_fingerprint(&associated.0[0]),
        "an associated helper must not hide the same copy"
    );
}

#[test]
fn confinement_policy_has_one_core_type_and_the_shared_function_uses_it() {
    const OWNER: &str = "crates/sceneworks-core/src/safe_path.rs";
    fn definitions(source: &str) -> Vec<String> {
        #[derive(Default)]
        struct Definitions(Vec<String>);
        impl<'ast> Visit<'ast> for Definitions {
            fn visit_item_enum(&mut self, item: &'ast syn::ItemEnum) {
                let variants: Vec<_> = item.variants.iter().map(|v| v.ident.to_string()).collect();
                if item.ident == "Confinement" || variants == ["Lexical", "SymlinkSafe"] {
                    self.0.push(item.ident.to_string());
                }
                visit::visit_item_enum(self, item);
            }
            fn visit_item_struct(&mut self, item: &'ast syn::ItemStruct) {
                if item.ident == "Confinement" {
                    self.0.push(item.ident.to_string());
                }
                visit::visit_item_struct(self, item);
            }
            fn visit_item_type(&mut self, item: &'ast syn::ItemType) {
                if item.ident == "Confinement" {
                    self.0.push(item.ident.to_string());
                }
                visit::visit_item_type(self, item);
            }
        }
        let mut definitions = Definitions::default();
        definitions.visit_file(&parse(source));
        definitions.0
    }
    let root = root();
    let mut owners = Vec::new();
    for member in read_manifest(&root.join("Cargo.toml"))["workspace"]["members"]
        .as_array()
        .unwrap()
    {
        for path in rust_sources(&root.join(member.as_str().unwrap()).join("src")) {
            for name in definitions(&std::fs::read_to_string(&path).unwrap()) {
                owners.push((
                    path.strip_prefix(&root)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/"),
                    name,
                ));
            }
        }
    }
    assert_eq!(
        owners,
        [(OWNER.to_owned(), "Confinement".to_owned())],
        "confinement policy must use the core type instead of a copied or renamed contract"
    );
    let _: fn(&Path, &str, sceneworks_core::safe_path::Confinement) -> std::io::Result<PathBuf> =
        sceneworks_core::safe_path::confine_under;
    assert_eq!(
        definitions("enum Renamed { Lexical, SymlinkSafe }"),
        ["Renamed"]
    );
    assert_eq!(
        definitions("mod nested { struct Confinement; }"),
        ["Confinement"]
    );
    assert!(
        definitions("const PROSE: &str = \"enum Confinement { Lexical, SymlinkSafe }\";")
            .is_empty()
    );
}

/// Product code may neither link capture tooling nor import/include/launch its entry points.
/// Traverse the authored Rust module graph (all platform cfgs), excluding only explicit test
/// modules; a test declaration midway through a file never hides later production items.
#[test]
fn capture_adapters_are_not_product_runtime_dependencies() {
    fn is_test_module(module: &syn::ItemMod) -> bool {
        module.attrs.iter().any(|attr| {
            attr.path().is_ident("cfg")
                && attr.parse_args::<syn::Meta>().is_ok_and(
                    |meta| matches!(meta, syn::Meta::Path(path) if path.is_ident("test")),
                )
        })
    }
    #[derive(Default)]
    struct References(Vec<String>);
    impl<'ast> Visit<'ast> for References {
        fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
            if !is_test_module(node) {
                visit::visit_item_mod(self, node);
            }
        }
        fn visit_ident(&mut self, node: &'ast syn::Ident) {
            // Imports use syn::UseTree identifiers rather than syn::Path nodes.
            if node == "sceneworks_memory_adapter" {
                self.0.push(node.to_string());
            }
            visit::visit_ident(self, node);
        }
        fn visit_macro(&mut self, node: &'ast syn::Macro) {
            let tokens = node.tokens.to_string();
            if tokens.contains("sceneworks_memory_adapter")
                || tokens.contains("sceneworks-memory-adapter/src/")
            {
                self.0.push(tokens);
            }
            visit::visit_macro(self, node);
        }
        fn visit_expr_lit(&mut self, node: &'ast syn::ExprLit) {
            if let syn::Lit::Str(value) = &node.lit {
                let value = value.value();
                let name = value.rsplit(['/', '\\']).next().unwrap();
                if [
                    "memory-mlx-adapter",
                    "memory-candle-adapter",
                    "memory-mlx-adapter.exe",
                    "memory-candle-adapter.exe",
                ]
                .contains(&name)
                {
                    self.0.push(value);
                }
            }
            visit::visit_expr_lit(self, node);
        }
    }
    fn module_path(module: &syn::ItemMod, source_dir: &Path, module_dir: &Path) -> PathBuf {
        for attr in &module.attrs {
            if attr.path().is_ident("path") {
                if let syn::Meta::NameValue(value) = &attr.meta {
                    if let Expr::Lit(syn::ExprLit {
                        lit: syn::Lit::Str(path),
                        ..
                    }) = &value.value
                    {
                        return source_dir.join(path.value());
                    }
                }
            }
        }
        let file = module_dir.join(format!("{}.rs", module.ident));
        if file.is_file() {
            file
        } else {
            module_dir.join(module.ident.to_string()).join("mod.rs")
        }
    }
    fn scan_items(
        items: &[Item],
        source_dir: &Path,
        module_dir: &Path,
        seen: &mut BTreeSet<PathBuf>,
        offenders: &mut Vec<String>,
    ) {
        for item in items {
            if let Item::Mod(module) = item {
                if is_test_module(module) {
                    continue;
                }
                if let Some((_, items)) = &module.content {
                    let nested = module_dir.join(module.ident.to_string());
                    scan_items(items, &nested, &nested, seen, offenders);
                } else {
                    scan_file(
                        &module_path(module, source_dir, module_dir),
                        false,
                        seen,
                        offenders,
                    );
                }
            } else {
                let mut references = References::default();
                references.visit_item(item);
                offenders.extend(
                    references
                        .0
                        .into_iter()
                        .map(|reference| format!("{}: {reference}", source_dir.display())),
                );
            }
        }
    }
    fn scan_file(
        path: &Path,
        crate_root: bool,
        seen: &mut BTreeSet<PathBuf>,
        offenders: &mut Vec<String>,
    ) {
        assert!(
            path.is_file(),
            "unresolved product module {}",
            path.display()
        );
        let path = path.canonicalize().unwrap();
        if !seen.insert(path.clone()) {
            return;
        }
        let source = std::fs::read_to_string(&path).unwrap();
        let file = parse(&source);
        let parent = path.parent().unwrap();
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let module_dir = if crate_root || stem == "mod" {
            parent.to_path_buf()
        } else {
            parent.join(stem)
        };
        scan_items(&file.items, parent, &module_dir, seen, offenders);
    }
    let manifests = workspace_manifests();
    let inbound: Vec<_> = internal_edges(&manifests)
        .into_iter()
        .filter(|(_, to)| to == "sceneworks-memory-adapter")
        .collect();
    assert!(
        inbound.is_empty(),
        "capture tooling acquired product callers: {inbound:?}"
    );
    // The dependency check inspects package identities even under aliases/target/dev tables.
    let mut mutated = manifests.clone();
    let product = mutated
        .iter_mut()
        .find(|(name, _)| name == "sceneworks-core")
        .unwrap();
    let dependency: toml::Value = "[target.'cfg(windows)'.dependencies]\ncapture_alias = { package = \"sceneworks-memory-adapter\", path = \"../sceneworks-memory-adapter\" }".parse().unwrap();
    product
        .1
        .as_table_mut()
        .unwrap()
        .insert("target".into(), dependency["target"].clone());
    assert!(internal_edges(&mutated)
        .iter()
        .any(|(_, to)| to == "sceneworks-memory-adapter"));
    let mut seen = BTreeSet::new();
    let mut offenders = Vec::new();
    let workspace = read_manifest(&root().join("Cargo.toml"));
    for member in workspace["workspace"]["members"].as_array().unwrap() {
        let directory = root().join(member.as_str().unwrap());
        let manifest = read_manifest(&directory.join("Cargo.toml"));
        if manifest["package"]["name"].as_str() == Some("sceneworks-memory-adapter") {
            continue;
        }
        let mut roots = BTreeSet::new();
        for candidate in ["src/lib.rs", "src/main.rs", "build.rs"] {
            if directory.join(candidate).is_file() {
                roots.insert(directory.join(candidate));
            }
        }
        if let Some(path) = manifest
            .get("lib")
            .and_then(|lib| lib.get("path"))
            .and_then(toml::Value::as_str)
        {
            roots.insert(directory.join(path));
        }
        if let Some(bins) = manifest.get("bin").and_then(toml::Value::as_array) {
            for bin in bins {
                if let Some(path) = bin.get("path").and_then(toml::Value::as_str) {
                    roots.insert(directory.join(path));
                }
            }
        }
        let bins = directory.join("src/bin");
        if bins.is_dir()
            && manifest["package"]
                .get("autobins")
                .and_then(toml::Value::as_bool)
                != Some(false)
        {
            for entry in std::fs::read_dir(bins).unwrap() {
                let path = entry.unwrap().path();
                if path.extension().is_some_and(|ext| ext == "rs") {
                    roots.insert(path);
                } else if path.is_dir() && path.join("main.rs").is_file() {
                    roots.insert(path.join("main.rs"));
                }
            }
        }
        for path in roots {
            scan_file(&path, true, &mut seen, &mut offenders);
        }
    }
    assert!(
        offenders.is_empty(),
        "product code reaches capture tooling: {offenders:?}"
    );
    for mutation in [
        "use sceneworks_memory_adapter as protocol;",
        "include!(\"../../sceneworks-memory-adapter/src/bin/mlx.rs\");",
        "fn launch() { Command::new(\"memory-mlx-adapter\"); }",
        "#[cfg(test)] mod tests { fn fixture() {} } fn live() { sceneworks_memory_adapter::planned(); }",
    ] {
        let mut references = References::default();
        references.visit_file(&parse(mutation));
        assert!(!references.0.is_empty(), "boundary must catch {mutation}");
    }
    let mut tests = References::default();
    tests.visit_file(&parse(
        "#[cfg(test)] mod tests { use sceneworks_memory_adapter as fixture; }",
    ));
    assert!(
        tests.0.is_empty(),
        "explicit test ownership is distinct from product callers"
    );
}

#[test]
fn api_lib_does_not_gain_helper_implementations() {
    let source = std::fs::read_to_string(root().join("apps/rust-api/src/lib.rs")).unwrap();
    let existing: BTreeSet<_> = include_str!("../tests/architecture/api_lib_helpers.txt")
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();
    let added: Vec<_> = parse(&source)
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(function) => Some(function.sig.ident.to_string()),
            _ => None,
        })
        .filter(|name| !existing.contains(name.as_str()))
        .collect();
    assert!(
        added.is_empty(),
        "new API helper implementations belong in an area owner, not lib.rs: {added:?}"
    );
}

fn declared_api_routes(source: &str) -> BTreeMap<String, BTreeSet<String>> {
    #[derive(Default)]
    struct Methods(BTreeSet<String>);
    fn method_name(name: &str) -> bool {
        ["get", "head", "post", "put", "patch", "delete", "options"].contains(&name)
    }
    impl<'ast> Visit<'ast> for Methods {
        fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
            if let Expr::Path(path) = call.func.as_ref() {
                let name = path.path.segments.last().unwrap().ident.to_string();
                if method_name(&name) {
                    self.0.insert(name.to_ascii_uppercase());
                }
            }
            visit::visit_expr_call(self, call);
        }
        fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
            let name = call.method.to_string();
            if method_name(&name) {
                self.0.insert(name.to_ascii_uppercase());
            }
            visit::visit_expr_method_call(self, call);
        }
    }
    #[derive(Default)]
    struct Routes(BTreeMap<String, BTreeSet<String>>);
    impl<'ast> Visit<'ast> for Routes {
        fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
            if call.method == "route" {
                assert_eq!(call.args.len(), 2, "route declaration shape changed");
                let path = match &call.args[0] {
                    Expr::Lit(syn::ExprLit {
                        lit: syn::Lit::Str(path),
                        ..
                    }) => path.value(),
                    Expr::Path(path) if path.path.is_ident("UI_PREFERENCES_PATH") => {
                        "/api/v1/ui-preferences".into()
                    }
                    _ => panic!("route path requires an explicit contract mapping"),
                };
                let mut methods = Methods::default();
                methods.visit_expr(&call.args[1]);
                if methods.0.contains("GET") {
                    methods.0.insert("HEAD".into());
                }
                assert!(
                    !methods.0.is_empty(),
                    "route methods require an explicit contract mapping"
                );
                self.0.entry(path).or_default().extend(methods.0);
            }
            visit::visit_expr_method_call(self, call);
        }
    }
    let mut routes = Routes::default();
    routes.visit_file(&parse(source));
    routes.0
}

#[test]
fn api_route_contract_covers_actual_area_builders() {
    let root = root();
    let mut files = vec![root.join("apps/rust-api/src/lib.rs")];
    files.extend(rust_sources(&root.join("apps/rust-api/src/router")));
    let mut actual: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for file in files {
        for (path, methods) in declared_api_routes(&std::fs::read_to_string(file).unwrap()) {
            actual.entry(path).or_default().extend(methods);
        }
    }
    let table =
        std::fs::read_to_string(root.join("apps/rust-api/src/tests/route_contract.tsv")).unwrap();
    let mut expected: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for line in table
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
    {
        let row: Vec<_> = line.split('\t').collect();
        assert_eq!(row.len(), 3);
        assert!(
            expected
                .entry(row[1].into())
                .or_default()
                .insert(row[0].into()),
            "duplicate route contract row"
        );
    }
    assert_eq!(
        actual, expected,
        "update the real router/authentication regression table when route declarations change"
    );
}

// ---------------------------------------------------------------------------
// TOOL-4 narrow structural guards (`SW-6983`, `REG-5`, `REG-6`, `DEC-6`)
// ---------------------------------------------------------------------------

fn is_allowed_inference_dependency(package: &str) -> bool {
    matches!(
        package,
        "runtime-macos"
            | "runtime-cuda"
            | "runtime-cpu"
            | "runtime-ios"
            | "runtime-catalog"
            | "sceneworks-gen-core"
            | "core-llm"
            | "load-progress"
    ) || package.starts_with("sceneworks-gen-core-")
}

fn is_forbidden_direct_inference_family_crate(package: &str) -> bool {
    package.starts_with("mlx-gen")
        || package.starts_with("candle-gen")
        || package.starts_with("candle-audio")
        || matches!(package, "mlx-llm" | "candle-llm")
}

fn collect_forbidden_inference_deps_in_table(
    owner: &str,
    deps: &toml::value::Table,
    offenders: &mut Vec<String>,
) {
    for (alias, value) in deps {
        let package = value
            .as_table()
            .and_then(|table| table.get("package"))
            .and_then(toml::Value::as_str)
            .unwrap_or(alias.as_str());
        let from_inference_git = value
            .as_table()
            .and_then(|table| table.get("git"))
            .and_then(toml::Value::as_str)
            .is_some_and(|git| git.contains("SceneWorks/inference"));
        if is_forbidden_direct_inference_family_crate(package)
            || (from_inference_git && !is_allowed_inference_dependency(package))
        {
            offenders.push(format!("{owner}: `{alias}` -> `{package}`"));
        }
    }
}

fn forbidden_direct_inference_dependencies(
    workspace_manifest: &toml::Value,
    member_manifests: &[(String, toml::Value)],
) -> Vec<String> {
    let mut offenders = Vec::new();
    if let Some(workspace_deps) = workspace_manifest
        .get("workspace")
        .and_then(|ws| ws.get("dependencies"))
        .and_then(toml::Value::as_table)
    {
        collect_forbidden_inference_deps_in_table(
            "Cargo.toml [workspace.dependencies]",
            workspace_deps,
            &mut offenders,
        );
    }
    for (name, manifest) in member_manifests {
        for table in dependency_tables(manifest) {
            collect_forbidden_inference_deps_in_table(name, table, &mut offenders);
        }
    }
    offenders.sort();
    offenders
}

#[test]
fn reg5_workspace_manifests_depend_only_on_inference_bundles_and_contracts() {
    let root_manifest = read_manifest(&root().join("Cargo.toml"));
    let members = workspace_manifests();
    assert!(
        !members.is_empty(),
        "workspace_manifests must load member manifests"
    );
    let offenders = forbidden_direct_inference_dependencies(&root_manifest, &members);
    assert!(
        offenders.is_empty(),
        "REG-5 violation: SceneWorks manifests must depend only on `runtime-*` bundles and \
         contract crates (`sceneworks-gen-core*`, `core-llm`, `load-progress`), never direct \
         family crates: {offenders:?}"
    );
}

#[test]
fn reg5_bundle_only_guard_rejects_synthetic_direct_family_crate_dependencies() {
    let valid_root: toml::Value = r#"
[workspace.dependencies]
runtime-macos = { git = "https://github.com/SceneWorks/inference", rev = "0f1b7aab" }
sceneworks-gen-core = { git = "https://github.com/SceneWorks/inference", rev = "0f1b7aab" }
core-llm = { git = "https://github.com/SceneWorks/inference", rev = "0f1b7aab" }
load-progress = { git = "https://github.com/SceneWorks/inference", rev = "0f1b7aab" }

[patch.crates-io]
candle-core = { git = "https://github.com/SceneWorks/candle", rev = "deadbeef" }
"#
    .parse()
    .unwrap();
    let valid_member: toml::Value = r#"
[package]
name = "fixture-consumer"
[dependencies]
runtime-macos = { workspace = true }
gen_core = { package = "sceneworks-gen-core", workspace = true }
"#
    .parse()
    .unwrap();
    assert!(
        forbidden_direct_inference_dependencies(
            &valid_root,
            &[("fixture-consumer".into(), valid_member)],
        )
        .is_empty(),
        "bundle and contract dependencies (plus [patch]) must be accepted"
    );

    let violating_root: toml::Value = r#"
[workspace.dependencies]
mlx-gen-flux = { git = "https://github.com/SceneWorks/inference", rev = "0f1b7aab" }
"#
    .parse()
    .unwrap();
    let violating_member: toml::Value = r#"
[package]
name = "fixture-violator"
[dependencies]
krea_alias = { package = "candle-gen-krea", git = "https://github.com/SceneWorks/inference", rev = "0f1b7aab" }
[target.'cfg(target_os = "macos")'.dev-dependencies]
mlx-llm = { git = "https://github.com/SceneWorks/inference", rev = "0f1b7aab" }
[dev-dependencies]
candle-audio-yue2 = { git = "https://github.com/SceneWorks/inference", rev = "0f1b7aab" }
"#
    .parse()
    .unwrap();
    let offenders = forbidden_direct_inference_dependencies(
        &violating_root,
        &[("fixture-violator".into(), violating_member)],
    );
    assert_eq!(
        offenders.len(),
        4,
        "guard must catch direct, aliased, target-scoped, and dev direct family crates: {offenders:?}"
    );
}

const RUNTIME_BUNDLE_CRATES: &[&str] = &[
    "runtime_macos",
    "runtime_cuda",
    "runtime_cpu",
    "runtime_ios",
];

fn collect_runtime_bundle_aliases_in_use_tree(
    tree: &syn::UseTree,
    at_root: bool,
    bundle_names: &mut BTreeSet<String>,
) -> bool {
    match tree {
        syn::UseTree::Rename(rename) if at_root => {
            let source = rename.ident.to_string();
            let alias = rename.rename.to_string();
            if alias != "_" && bundle_names.contains(&source) {
                bundle_names.insert(alias)
            } else {
                false
            }
        }
        syn::UseTree::Group(group) if at_root => {
            let mut changed = false;
            for item in &group.items {
                changed |= collect_runtime_bundle_aliases_in_use_tree(item, true, bundle_names);
            }
            changed
        }
        syn::UseTree::Path(path) if at_root && path.ident == "self" => {
            collect_runtime_bundle_aliases_in_use_tree(&path.tree, true, bundle_names)
        }
        _ => false,
    }
}

fn collect_runtime_bundle_names(file: &syn::File) -> BTreeSet<String> {
    struct AliasVisitor<'a> {
        bundle_names: &'a mut BTreeSet<String>,
        changed: bool,
    }
    impl<'ast> Visit<'ast> for AliasVisitor<'_> {
        fn visit_item_use(&mut self, item: &'ast syn::ItemUse) {
            if collect_runtime_bundle_aliases_in_use_tree(&item.tree, true, self.bundle_names) {
                self.changed = true;
            }
            visit::visit_item_use(self, item);
        }

        fn visit_item_extern_crate(&mut self, item: &'ast syn::ItemExternCrate) {
            if let Some((_, rename)) = &item.rename {
                let source = item.ident.to_string();
                let alias = rename.to_string();
                if alias != "_"
                    && self.bundle_names.contains(&source)
                    && self.bundle_names.insert(alias)
                {
                    self.changed = true;
                }
            }
            visit::visit_item_extern_crate(self, item);
        }
    }

    let mut bundle_names: BTreeSet<String> = RUNTIME_BUNDLE_CRATES
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    loop {
        let mut visitor = AliasVisitor {
            bundle_names: &mut bundle_names,
            changed: false,
        };
        visitor.visit_file(file);
        if !visitor.changed {
            break;
        }
    }
    bundle_names
}

fn runtime_providers_imports_in_use_tree(
    tree: &syn::UseTree,
    prefix: Option<&str>,
    bundle_names: &BTreeSet<String>,
    offenders: &mut Vec<String>,
) {
    match tree {
        syn::UseTree::Path(path) => {
            let ident = path.ident.to_string();
            if let Some(bundle) = prefix {
                if ident == "providers" {
                    offenders.push(format!("{bundle}::providers"));
                    return;
                }
            }
            let next_prefix = if prefix.is_none() && bundle_names.contains(&ident) {
                Some(ident)
            } else {
                None
            };
            runtime_providers_imports_in_use_tree(
                &path.tree,
                next_prefix.as_deref(),
                bundle_names,
                offenders,
            );
        }
        syn::UseTree::Name(name) => {
            if let Some(bundle) = prefix {
                if name.ident == "providers" {
                    offenders.push(format!("{bundle}::providers"));
                }
            }
        }
        syn::UseTree::Rename(rename) => {
            if let Some(bundle) = prefix {
                if rename.ident == "providers" {
                    offenders.push(format!("{bundle}::providers"));
                }
            }
        }
        syn::UseTree::Group(group) => {
            for item in &group.items {
                runtime_providers_imports_in_use_tree(item, prefix, bundle_names, offenders);
            }
        }
        syn::UseTree::Glob(_) => {
            if let Some(bundle) = prefix {
                offenders.push(format!("{bundle}::*"));
            }
        }
    }
}

fn scan_tokens_for_runtime_providers(
    tokens: proc_macro2::TokenStream,
    bundle_names: &BTreeSet<String>,
    offenders: &mut Vec<String>,
) {
    use proc_macro2::TokenTree;
    let list: Vec<TokenTree> = tokens.into_iter().collect();
    for window in list.windows(4) {
        if let [TokenTree::Ident(bundle), TokenTree::Punct(c1), TokenTree::Punct(c2), TokenTree::Ident(member)] =
            window
        {
            let bundle_str = bundle.to_string();
            if c1.as_char() == ':'
                && c2.as_char() == ':'
                && member == "providers"
                && bundle_names.contains(&bundle_str)
            {
                offenders.push(format!("{bundle_str}::providers"));
            }
        }
    }
    for token in list {
        if let TokenTree::Group(group) = token {
            scan_tokens_for_runtime_providers(group.stream(), bundle_names, offenders);
        }
    }
}

fn runtime_providers_imports(source: &str) -> Vec<String> {
    struct UseVisitor<'a> {
        bundle_names: &'a BTreeSet<String>,
        offenders: Vec<String>,
    }
    impl<'ast> Visit<'ast> for UseVisitor<'_> {
        fn visit_item_use(&mut self, item: &'ast syn::ItemUse) {
            runtime_providers_imports_in_use_tree(
                &item.tree,
                None,
                self.bundle_names,
                &mut self.offenders,
            );
            visit::visit_item_use(self, item);
        }
    }

    let file = parse(source);
    let bundle_names = collect_runtime_bundle_names(&file);
    let mut offenders = Vec::new();
    let mut visitor = UseVisitor {
        bundle_names: &bundle_names,
        offenders: Vec::new(),
    };
    visitor.visit_file(&file);
    offenders.extend(visitor.offenders);
    scan_tokens_for_runtime_providers(file.into_token_stream(), &bundle_names, &mut offenders);
    offenders.sort();
    offenders.dedup();
    offenders
}

fn rust_sources_excluding_build_dirs(dir: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return paths;
    };
    for entry in entries {
        let path = entry.unwrap().path();
        if path.is_dir() {
            if matches!(
                path.file_name().and_then(|n| n.to_str()),
                Some("target" | "node_modules" | ".git")
            ) {
                continue;
            }
            paths.extend(rust_sources_excluding_build_dirs(&path));
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            paths.push(path);
        }
    }
    paths.sort();
    paths
}

#[test]
fn reg6_providers_import_guard_rejects_violations_and_accepts_facades_and_comments() {
    for violating in [
        "use runtime_cuda::providers::kolors;",
        "use runtime_macos::{utilities, providers::flux};",
        "use runtime_macos::providers as p;",
        "fn call() { let _ = runtime_cpu::providers::foo::bar(); }",
        "fn call() { let _ = runtime_ios::providers::baz(); }",
        "use runtime_macos as platform_runtime; use platform_runtime::providers::minimax_h3;",
        "use {runtime_macos as platform_runtime}; fn f() { let _ = platform_runtime::providers::wan::config::MAX_AREA_14B; }",
        "extern crate runtime_cuda as rt; fn f() { rt::providers::kolors::x(); }",
        "use runtime_macos::*;",
        "use runtime_macos as platform_runtime; use platform_runtime::*;",
    ] {
        assert!(
            !runtime_providers_imports(violating).is_empty(),
            "REG-6 guard must reject `{violating}`"
        );
    }

    let clean = r#"
        // runtime_cuda::providers::kolors must never be imported in code.
        use runtime_macos as platform_runtime;
        use platform_runtime::memory_helpers::minimax_h3;
        use runtime_cuda::memory_helpers::flux::memory_strategy;
        use runtime_macos::utilities::face::FaceAnalysis;
        use runtime_macos::converters::wan::product_load;
        use runtime_cuda::calibration::kolors::KolorsControl;
        fn helper() -> &'static str {
            "runtime_macos::providers::flux"
        }
    "#;
    assert!(
        runtime_providers_imports(clean).is_empty(),
        "REG-6 guard must accept clean bundle facades, comments, and string literals"
    );
}

#[test]
fn reg6_zero_runtime_providers_imports_in_sceneworks() {
    let repo_root = root();
    let mut offenders = Vec::new();
    for subtree in ["crates", "apps"] {
        for path in rust_sources_excluding_build_dirs(&repo_root.join(subtree)) {
            let source = std::fs::read_to_string(&path).unwrap();
            let hits = runtime_providers_imports(&source);
            if !hits.is_empty() {
                let rel = path
                    .strip_prefix(&repo_root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                offenders.push(format!("{rel}: {}", hits.join(", ")));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "REG-6 violation: SceneWorks must import bundle facades (`utilities`, `converters`, \
         `memory_helpers`, `calibration`, `media`) or `catalog()`, never `runtime_*::providers`: \
         {offenders:#?}"
    );
}

// ---------------------------------------------------------------------------
// TOOL-4 / B5 narrow structural guard (`SW-6984`, `ENG-7-6`, `PLAN §6.6`)
// ---------------------------------------------------------------------------

const RETIRED_LEGACY_HIRES_SYMBOLS: &[&str] = &[
    "HiresFixPlan",
    "resolve_hires_fix_plan",
    "hires_fix_reference_count",
    "hires_first_pass_context",
    "generate_one_with_hires",
    "generate_one_with_hires_on_surface",
    "build_hires_refinement_request",
    "compile_hires_render_plans",
    "compile_optional_hires_render_plans",
    "hires_render_plan",
];

fn has_cfg_test_attr(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        if !attr.path().is_ident("cfg") {
            return false;
        }
        let mut is_test = false;
        let _ = attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("test") {
                is_test = true;
            }
            Ok(())
        });
        is_test
    })
}

fn scan_tokens_for_retired_hires_symbols(
    tokens: proc_macro2::TokenStream,
    offenders: &mut BTreeSet<String>,
) {
    use proc_macro2::TokenTree;
    for token in tokens {
        match token {
            TokenTree::Ident(ident) => {
                let raw = ident.to_string();
                let name = raw.strip_prefix("r#").unwrap_or(&raw);
                if RETIRED_LEGACY_HIRES_SYMBOLS.contains(&name) {
                    offenders.insert(name.to_owned());
                }
            }
            TokenTree::Group(group) => {
                scan_tokens_for_retired_hires_symbols(group.stream(), offenders);
            }
            _ => {}
        }
    }
}

fn retired_legacy_hires_symbols_in_production_items(source: &str) -> Vec<String> {
    let file = parse(source);
    let mut offenders = BTreeSet::new();
    for item in file.items {
        let attrs: &[syn::Attribute] = match &item {
            syn::Item::Const(i) => &i.attrs,
            syn::Item::Enum(i) => &i.attrs,
            syn::Item::ExternCrate(i) => &i.attrs,
            syn::Item::Fn(i) => &i.attrs,
            syn::Item::ForeignMod(i) => &i.attrs,
            syn::Item::Impl(i) => &i.attrs,
            syn::Item::Macro(i) => &i.attrs,
            syn::Item::Mod(i) => &i.attrs,
            syn::Item::Static(i) => &i.attrs,
            syn::Item::Struct(i) => &i.attrs,
            syn::Item::Trait(i) => &i.attrs,
            syn::Item::TraitAlias(i) => &i.attrs,
            syn::Item::Type(i) => &i.attrs,
            syn::Item::Union(i) => &i.attrs,
            syn::Item::Use(i) => &i.attrs,
            _ => &[],
        };
        if has_cfg_test_attr(attrs) {
            continue;
        }
        scan_tokens_for_retired_hires_symbols(item.into_token_stream(), &mut offenders);
    }
    offenders.into_iter().collect()
}

fn is_test_only_rust_path(rel: &str) -> bool {
    rel.ends_with("/tests.rs")
        || rel.ends_with("_tests.rs")
        || rel.contains("/tests/")
        || rel.ends_with("/test_support.rs")
}

#[test]
fn b5_legacy_hires_symbol_guard_rejects_retired_symbols_and_accepts_shared_multipass() {
    for symbol in RETIRED_LEGACY_HIRES_SYMBOLS {
        let snippet = format!("fn helper() {{ let _ = {symbol}; }}");
        assert_eq!(
            retired_legacy_hires_symbols_in_production_items(&snippet),
            vec![(*symbol).to_owned()],
            "B5 guard must catch retired symbol `{symbol}`"
        );
        let raw_snippet = format!("fn helper() {{ let _ = r#{symbol}; }}");
        assert_eq!(
            retired_legacy_hires_symbols_in_production_items(&raw_snippet),
            vec![(*symbol).to_owned()],
            "B5 guard must catch raw-ident retired symbol `r#{symbol}`"
        );
    }

    let clean = r#"
        fn execute(refinement: HiresRefinement) {
            let _ = compile_hires_multi_pass_plan();
            let _ = render_hires_multi_pass_on_surface();
            let _ = drive_hires_passes();
            let _ = derive_base_pass_memory_context();
        }
        #[cfg(test)]
        mod tests {
            fn uses_retired_only_in_tests() {
                let _ = HiresFixPlan;
            }
        }
    "#;
    assert!(
        retired_legacy_hires_symbols_in_production_items(clean).is_empty(),
        "B5 guard must accept shared planned multi-pass symbols and ignore #[cfg(test)] items"
    );
}

#[test]
fn b5_zero_retired_legacy_hires_symbols_in_worker_production_code() {
    let repo_root = root();
    let worker_src = repo_root.join("crates/sceneworks-worker/src");
    let mut offenders = Vec::new();
    for path in rust_sources_excluding_build_dirs(&worker_src) {
        let rel = path
            .strip_prefix(&repo_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if is_test_only_rust_path(&rel) {
            continue;
        }
        let source = std::fs::read_to_string(&path).unwrap();
        let hits = retired_legacy_hires_symbols_in_production_items(&source);
        if !hits.is_empty() {
            offenders.push(format!("{rel}: {}", hits.join(", ")));
        }
    }
    assert!(
        offenders.is_empty(),
        "B5 / SW-6984 violation: retired legacy Hires.fix production symbols remain in \
         crates/sceneworks-worker/src: {offenders:#?}"
    );
}

// ---------------------------------------------------------------------------
// SW-7055 / APP-4 / DEC-6 / PAT-9: Narrow, self-verifying structural guards
// for ADM-1, ADM-2, ADM-4, ADM-5, and ADM-6 / PAT-9
// ---------------------------------------------------------------------------

fn item_attrs(item: &syn::Item) -> &[syn::Attribute] {
    match item {
        syn::Item::Const(i) => &i.attrs,
        syn::Item::Enum(i) => &i.attrs,
        syn::Item::ExternCrate(i) => &i.attrs,
        syn::Item::Fn(i) => &i.attrs,
        syn::Item::ForeignMod(i) => &i.attrs,
        syn::Item::Impl(i) => &i.attrs,
        syn::Item::Macro(i) => &i.attrs,
        syn::Item::Mod(i) => &i.attrs,
        syn::Item::Static(i) => &i.attrs,
        syn::Item::Struct(i) => &i.attrs,
        syn::Item::Trait(i) => &i.attrs,
        syn::Item::TraitAlias(i) => &i.attrs,
        syn::Item::Type(i) => &i.attrs,
        syn::Item::Union(i) => &i.attrs,
        syn::Item::Use(i) => &i.attrs,
        _ => &[],
    }
}

/// True when an attribute list carries `#[cfg(test)]` or `#[cfg(all(test, ...))]`.
fn has_any_cfg_test_attr(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        if !attr.path().is_ident("cfg") {
            return false;
        }
        let mut is_test = false;
        let _ = attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("test") {
                is_test = true;
            } else if meta.path.is_ident("all") {
                let _ = meta.parse_nested_meta(|inner| {
                    if inner.path.is_ident("test") {
                        is_test = true;
                    }
                    Ok(())
                });
            }
            Ok(())
        });
        is_test
    })
}

const ADM1_FORBIDDEN_RAW_BUDGET_PROBES: &[&str] = &[
    "nvidia_vram_budget_gb",
    "nvidia_vram_budget_gb_fresh_blocking",
    "total_unified_memory_gb",
    "total_unified_memory_bytes",
    "available_unified_memory_bytes",
    "host_available_bytes",
    "live_capped_budget",
    "live_capped_budget_fresh_blocking",
    "live_request_budget",
    "mlx_tier_budget",
];

fn adm1_raw_budget_probe_calls(source: &str) -> Vec<String> {
    struct ProbeCallVisitor {
        offenders: BTreeSet<String>,
    }
    impl<'ast> Visit<'ast> for ProbeCallVisitor {
        fn visit_item(&mut self, item: &'ast syn::Item) {
            if has_any_cfg_test_attr(item_attrs(item)) {
                return;
            }
            visit::visit_item(self, item);
        }

        fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
            if let Expr::Path(path) = call.func.as_ref() {
                if let Some(last) = path.path.segments.last() {
                    let name = last.ident.to_string();
                    if ADM1_FORBIDDEN_RAW_BUDGET_PROBES.contains(&name.as_str()) {
                        self.offenders.insert(name);
                    }
                }
            }
            visit::visit_expr_call(self, call);
        }
    }

    let file = parse(source);
    let mut visitor = ProbeCallVisitor {
        offenders: BTreeSet::new(),
    };
    visitor.visit_file(&file);
    visitor.offenders.into_iter().collect()
}

#[test]
fn adm1_raw_budget_probe_guard_rejects_violations_and_accepts_unified_probes() {
    for violating in [
        "async fn check() { let _ = crate::gpu::nvidia_vram_budget_gb(\"0\").await; }",
        "fn check() { let _ = crate::gpu::nvidia_vram_budget_gb_fresh_blocking(\"0\"); }",
        "async fn check() { let _ = crate::gpu::total_unified_memory_gb().await; }",
        "fn check() { let _ = total_unified_memory_bytes(); }",
        "fn check() { let _ = available_unified_memory_bytes(); }",
        "async fn check() { let _ = host_available_bytes().await; }",
        "fn check() { let _ = crate::mlx_fit_gate::live_request_budget(\"flux\"); }",
        "async fn check() { let _ = crate::generator_cache::mlx_tier_budget(\"flux\").await; }",
    ] {
        assert!(
            !adm1_raw_budget_probe_calls(violating).is_empty(),
            "ADM-1 guard must reject `{violating}`"
        );
    }

    let clean = r#"
        // crate::gpu::nvidia_vram_budget_gb("0") is documented in prose only.
        async fn check() {
            let _ = crate::admission::budget::probe_host_available_bytes().await;
            let _ = crate::admission::budget::probe_mlx_tier_budget("flux").await;
            let _ = "total_unified_memory_gb()";
        }
        #[cfg(test)]
        mod tests {
            async fn test_only() {
                let _ = crate::gpu::nvidia_vram_budget_gb("0").await;
            }
        }
    "#;
    assert!(
        adm1_raw_budget_probe_calls(clean).is_empty(),
        "ADM-1 guard must accept unified admission::budget probes, comments, literals, and tests"
    );
}

#[test]
fn adm1_zero_raw_budget_probes_outside_admission_budget() {
    let repo_root = root();
    let allowlist = [
        "crates/sceneworks-worker/src/admission/budget.rs",
        "crates/sceneworks-worker/src/gpu.rs",
        "crates/sceneworks-worker/src/job_metrics.rs",
        "crates/sceneworks-worker/src/generator_cache.rs",
    ];
    let mut offenders = Vec::new();
    for subtree in ["crates/sceneworks-worker/src", "apps/rust-api/src"] {
        for path in rust_sources_excluding_build_dirs(&repo_root.join(subtree)) {
            let rel = path
                .strip_prefix(&repo_root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            if is_test_only_rust_path(&rel)
                || rel.ends_with("_smoke.rs")
                || allowlist.contains(&rel.as_str())
            {
                continue;
            }
            let source = std::fs::read_to_string(&path).unwrap();
            let hits = adm1_raw_budget_probe_calls(&source);
            if !hits.is_empty() {
                offenders.push(format!("{rel}: {}", hits.join(", ")));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "ADM-1 violation: production admission code must probe exclusively via admission::budget:\n{offenders:#?}"
    );
}

const ADM2_FORBIDDEN_BACKEND_IDENTS: &[&str] = &[
    "mlx_rs",
    "cudarc",
    "runtime_macos",
    "runtime_cuda",
    "runtime_cpu",
    "runtime_ios",
];

fn adm2_backend_conditional_violations(source: &str) -> Vec<String> {
    fn scan_cfg_tokens(tokens: proc_macro2::TokenStream, offenders: &mut BTreeSet<String>) {
        use proc_macro2::TokenTree;
        for token in tokens {
            match token {
                TokenTree::Ident(ident) => {
                    let s = ident.to_string();
                    if matches!(
                        s.as_str(),
                        "target_os" | "target_arch" | "target_family" | "native_lane"
                    ) {
                        offenders.insert(format!("cfg({s})"));
                    }
                }
                TokenTree::Literal(lit) => {
                    let s = lit.to_string();
                    if s.contains("macos")
                        || s.contains("backend-candle")
                        || s.contains("windows")
                        || s.contains("linux")
                    {
                        offenders.insert(format!("cfg({s})"));
                    }
                }
                TokenTree::Group(group) => scan_cfg_tokens(group.stream(), offenders),
                _ => {}
            }
        }
    }

    fn scan_backend_idents(tokens: proc_macro2::TokenStream, offenders: &mut BTreeSet<String>) {
        use proc_macro2::TokenTree;
        for token in tokens {
            match token {
                TokenTree::Ident(ident) => {
                    let raw = ident.to_string();
                    let name = raw.strip_prefix("r#").unwrap_or(&raw);
                    if ADM2_FORBIDDEN_BACKEND_IDENTS.contains(&name) {
                        offenders.insert(name.to_owned());
                    }
                }
                TokenTree::Group(group) => scan_backend_idents(group.stream(), offenders),
                _ => {}
            }
        }
    }

    struct CoreAdmissionVisitor {
        offenders: BTreeSet<String>,
    }
    impl<'ast> Visit<'ast> for CoreAdmissionVisitor {
        fn visit_item(&mut self, item: &'ast syn::Item) {
            if has_any_cfg_test_attr(item_attrs(item)) {
                return;
            }
            scan_backend_idents(item.into_token_stream(), &mut self.offenders);
            visit::visit_item(self, item);
        }

        fn visit_attribute(&mut self, attr: &'ast syn::Attribute) {
            if attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr") {
                if let syn::Meta::List(list) = &attr.meta {
                    scan_cfg_tokens(list.tokens.clone(), &mut self.offenders);
                }
            }
            visit::visit_attribute(self, attr);
        }
    }

    let file = parse(source);
    let mut visitor = CoreAdmissionVisitor {
        offenders: BTreeSet::new(),
    };
    visitor.visit_file(&file);
    visitor.offenders.into_iter().collect()
}

#[test]
fn adm2_core_admission_cfg_guard_rejects_violations_and_accepts_pure_core() {
    for violating in [
        "#[cfg(target_os = \"macos\")] fn mac_only() {}",
        "#[cfg(feature = \"backend-candle\")] fn candle_only() {}",
        "#[cfg(native_lane)] fn native_only() {}",
        "use mlx_rs::Array;",
        "fn probe() { let _ = cudarc::driver::result::init(); }",
        "use runtime_macos::catalog;",
        "fn helper() { #[cfg(target_os = \"windows\")] let _ = 1; }",
    ] {
        assert!(
            !adm2_backend_conditional_violations(violating).is_empty(),
            "ADM-2 guard must reject `{violating}`"
        );
    }

    let clean = r#"
        // Zero #[cfg(target_os = "macos")] or backend-candle gates in core admission.
        pub fn select(backend: &str) -> &'static str {
            if backend == "mlx" { "unified_memory" } else { "device_vram" }
        }
        #[cfg(test)]
        mod tests {
            #[cfg(target_os = "macos")]
            fn test_only() {}
        }
    "#;
    assert!(
        adm2_backend_conditional_violations(clean).is_empty(),
        "ADM-2 guard must accept pure backend-neutral core code and #[cfg(test)] modules"
    );
}

#[test]
fn adm2_zero_backend_conditional_admission_code_in_core() {
    let repo_root = root();
    let core_admission = repo_root.join("crates/sceneworks-core/src/admission");
    let sources = rust_sources_excluding_build_dirs(&core_admission);
    assert!(
        !sources.is_empty(),
        "expected production files in crates/sceneworks-core/src/admission"
    );
    let mut offenders = Vec::new();
    for path in sources {
        let rel = path
            .strip_prefix(&repo_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if is_test_only_rust_path(&rel) {
            continue;
        }
        let source = std::fs::read_to_string(&path).unwrap();
        let hits = adm2_backend_conditional_violations(&source);
        if !hits.is_empty() {
            offenders.push(format!("{rel}: {}", hits.join(", ")));
        }
    }
    assert!(
        offenders.is_empty(),
        "ADM-2 violation: crates/sceneworks-core/src/admission must stay pure & cfg-free:\n{offenders:#?}"
    );
}

const ADM4_RETIRED_BARE_REFUSAL_HELPERS: &[&str] =
    &["iris_plan_memory_error", "full_finetune_memory_error"];

fn adm4_bare_string_refusal_violations(
    source: &str,
    forbid_direct_invalid_payload: bool,
) -> Vec<String> {
    struct RefusalVisitor {
        forbid_direct_invalid_payload: bool,
        in_refusal_bridge: bool,
        offenders: BTreeSet<String>,
    }
    impl<'ast> Visit<'ast> for RefusalVisitor {
        fn visit_item(&mut self, item: &'ast syn::Item) {
            if has_any_cfg_test_attr(item_attrs(item)) {
                return;
            }
            visit::visit_item(self, item);
        }

        fn visit_item_fn(&mut self, func: &'ast syn::ItemFn) {
            if has_any_cfg_test_attr(&func.attrs) {
                return;
            }
            let fn_name = func.sig.ident.to_string();
            if ADM4_RETIRED_BARE_REFUSAL_HELPERS.contains(&fn_name.as_str()) {
                self.offenders.insert(format!("fn {fn_name}"));
            }
            let prev = self.in_refusal_bridge;
            if fn_name == "refusal_to_worker_error" {
                self.in_refusal_bridge = true;
            }
            visit::visit_item_fn(self, func);
            self.in_refusal_bridge = prev;
        }

        fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
            if let Expr::Path(path) = call.func.as_ref() {
                let segments: Vec<String> = path
                    .path
                    .segments
                    .iter()
                    .map(|s| s.ident.to_string())
                    .collect();
                if let Some(last) = segments.last() {
                    if ADM4_RETIRED_BARE_REFUSAL_HELPERS.contains(&last.as_str()) {
                        self.offenders.insert(last.clone());
                    }
                }
                if self.forbid_direct_invalid_payload
                    && !self.in_refusal_bridge
                    && segments.len() >= 2
                    && segments[segments.len() - 2] == "WorkerError"
                    && segments[segments.len() - 1] == "InvalidPayload"
                {
                    self.offenders
                        .insert("WorkerError::InvalidPayload".to_owned());
                }
            }
            visit::visit_expr_call(self, call);
        }
    }

    let file = parse(source);
    let mut visitor = RefusalVisitor {
        forbid_direct_invalid_payload,
        in_refusal_bridge: false,
        offenders: BTreeSet::new(),
    };
    visitor.visit_file(&file);
    visitor.offenders.into_iter().collect()
}

#[test]
fn adm4_bare_string_refusal_guard_rejects_violations_and_accepts_typed_refusals() {
    for (snippet, strict) in [
        ("pub fn iris_plan_memory_error() -> Option<String> { None }", false),
        ("fn check() { let _ = full_finetune_memory_error(); }", false),
        ("fn admit() -> Result<(), WorkerError> { Err(WorkerError::InvalidPayload(\"bare\".into())) }", true),
    ] {
        assert!(
            !adm4_bare_string_refusal_violations(snippet, strict).is_empty(),
            "ADM-4 guard must reject `{snippet}`"
        );
    }

    let clean = r#"
        pub(crate) fn refusal_to_worker_error(refusal: AdmissionRefusal) -> WorkerError {
            WorkerError::InvalidPayload(refusal.message)
        }
        fn admit() -> Result<(), WorkerError> {
            Err(refusal_to_worker_error(AdmissionRefusal::invalid_plan("r", AdmissionPhase::Plan, BudgetDomain::UnifiedMemory, "bad")))
        }
        #[cfg(test)]
        mod tests {
            fn test_only() {
                let _ = WorkerError::InvalidPayload("ok in tests".into());
            }
        }
    "#;
    assert!(
        adm4_bare_string_refusal_violations(clean, true).is_empty(),
        "ADM-4 guard must accept typed AdmissionRefusal conversions and #[cfg(test)] items"
    );
}

#[test]
fn adm4_zero_bare_string_admission_refusal_helpers() {
    let repo_root = root();
    let mut offenders = Vec::new();
    for subtree in ["crates/sceneworks-worker/src", "apps/rust-api/src"] {
        for path in rust_sources_excluding_build_dirs(&repo_root.join(subtree)) {
            let rel = path
                .strip_prefix(&repo_root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            if is_test_only_rust_path(&rel) {
                continue;
            }
            let strict = rel.starts_with("crates/sceneworks-worker/src/admission/");
            let source = std::fs::read_to_string(&path).unwrap();
            let hits = adm4_bare_string_refusal_violations(&source, strict);
            if !hits.is_empty() {
                offenders.push(format!("{rel}: {}", hits.join(", ")));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "ADM-4 violation: admission refusals must flow through typed AdmissionRefusal:\n{offenders:#?}"
    );
}

fn adm5_memory_strategy_write_sites(source: &str) -> Vec<String> {
    fn tokens_reference_memory_strategy_key(tokens: proc_macro2::TokenStream) -> bool {
        use proc_macro2::TokenTree;
        for token in tokens {
            match token {
                TokenTree::Literal(lit) if lit.to_string() == "\"memoryStrategy\"" => return true,
                TokenTree::Ident(ident) if ident == "MEMORY_STRATEGY_KEY" => return true,
                TokenTree::Group(group) if tokens_reference_memory_strategy_key(group.stream()) => {
                    return true;
                }
                _ => {}
            }
        }
        false
    }

    fn json_macro_writes_memory_strategy(tokens: proc_macro2::TokenStream) -> bool {
        use proc_macro2::TokenTree;
        let list: Vec<TokenTree> = tokens.into_iter().collect();
        for pair in list.windows(2) {
            if let [TokenTree::Literal(lit), TokenTree::Punct(punct)] = pair {
                if lit.to_string() == "\"memoryStrategy\"" && punct.as_char() == ':' {
                    return true;
                }
            }
        }
        for token in list {
            if let TokenTree::Group(group) = token {
                if json_macro_writes_memory_strategy(group.stream()) {
                    return true;
                }
            }
        }
        false
    }

    struct WriteVisitor {
        hits: BTreeSet<String>,
    }
    impl<'ast> Visit<'ast> for WriteVisitor {
        fn visit_item(&mut self, item: &'ast syn::Item) {
            if has_any_cfg_test_attr(item_attrs(item)) {
                return;
            }
            visit::visit_item(self, item);
        }

        fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
            let method = call.method.to_string();
            if matches!(method.as_str(), "insert" | "entry") {
                if let Some(first_arg) = call.args.first() {
                    if tokens_reference_memory_strategy_key(first_arg.into_token_stream()) {
                        self.hits.insert(format!(".{method}(memoryStrategy)"));
                    }
                }
            }
            visit::visit_expr_method_call(self, call);
        }

        fn visit_expr_assign(&mut self, assign: &'ast syn::ExprAssign) {
            if let Expr::Index(index_expr) = assign.left.as_ref() {
                if tokens_reference_memory_strategy_key(index_expr.index.to_token_stream()) {
                    self.hits.insert("[\"memoryStrategy\"] =".to_owned());
                }
            }
            visit::visit_expr_assign(self, assign);
        }

        fn visit_macro(&mut self, mac: &'ast syn::Macro) {
            if mac
                .path
                .segments
                .last()
                .is_some_and(|seg| seg.ident == "json")
                && json_macro_writes_memory_strategy(mac.tokens.clone())
            {
                self.hits
                    .insert("json!({ \"memoryStrategy\": ... })".to_owned());
            }
            visit::visit_macro(self, mac);
        }
    }

    let file = parse(source);
    let mut visitor = WriteVisitor {
        hits: BTreeSet::new(),
    };
    visitor.visit_file(&file);
    visitor.hits.into_iter().collect()
}

#[test]
fn adm5_single_memory_strategy_writer_guard_rejects_ad_hoc_writes_and_accepts_reads() {
    for violating in [
        "fn f(m: &mut Map) { m.insert(\"memoryStrategy\".to_owned(), val); }",
        "fn f(m: &mut Map) { m.insert(MEMORY_STRATEGY_KEY.to_owned(), val); }",
        "fn f(m: &mut Map) { m.entry(\"memoryStrategy\".to_owned()).or_insert(val); }",
        "fn f(v: &mut Value) { v[\"memoryStrategy\"] = Value::String(\"Resident\".into()); }",
        "fn f() -> Value { json!({ \"memoryStrategy\": { \"rung\": \"resident\" } }) }",
    ] {
        assert!(
            !adm5_memory_strategy_write_sites(violating).is_empty(),
            "ADM-5 guard must reject `{violating}`"
        );
    }

    let clean = r#"
        // m.insert("memoryStrategy", ...) in a comment is ignored.
        context!("memoryStrategy", Object("memory strategy"), Always, "memory execution receipt");
        fn read_and_strip(m: &mut Map) {
            let _ = m.get("memoryStrategy");
            m.remove("memoryStrategy");
            sceneworks_core::admission::stamp_memory_decision(m, &plan);
            sceneworks_core::admission::stamp_memory_strategy_rung(m, strategy, "candle", None, None);
        }
        #[cfg(test)]
        mod tests {
            fn fixture(m: &mut Map) {
                m.insert("memoryStrategy".to_owned(), json!({ "rung": "resident" }));
            }
        }
    "#;
    assert!(
        adm5_memory_strategy_write_sites(clean).is_empty(),
        "ADM-5 guard must accept reads, removals, schema declarations, canonical stamper calls, and tests"
    );
}

#[test]
fn adm5_single_memory_strategy_stamp_writer_across_workspace() {
    let repo_root = root();
    let canonical_owner = "crates/sceneworks-core/src/admission/decision.rs";
    let mut writers = Vec::new();
    for subtree in ["crates", "apps"] {
        for path in rust_sources_excluding_build_dirs(&repo_root.join(subtree)) {
            let rel = path
                .strip_prefix(&repo_root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            if is_test_only_rust_path(&rel) {
                continue;
            }
            let source = std::fs::read_to_string(&path).unwrap();
            let hits = adm5_memory_strategy_write_sites(&source);
            if !hits.is_empty() {
                writers.push((rel, hits));
            }
        }
    }
    assert_eq!(
        writers
            .iter()
            .map(|(rel, _)| rel.as_str())
            .collect::<Vec<_>>(),
        vec![canonical_owner],
        "ADM-5 violation: ONLY {canonical_owner} may write `memoryStrategy` in production Rust code; found: {writers:#?}"
    );
}

fn rust_enum_variants(source: &str, enum_name: &str) -> BTreeSet<String> {
    parse(source)
        .items
        .into_iter()
        .find_map(|item| match item {
            Item::Enum(e) if e.ident == enum_name => Some(
                e.variants
                    .into_iter()
                    .map(|v| v.ident.to_string())
                    .collect::<BTreeSet<_>>(),
            ),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing enum {enum_name}"))
}

fn collect_matched_enum_variants(
    source: &str,
    fn_name: &str,
    enum_qualifier: &str,
) -> BTreeSet<String> {
    fn visit_pat(pat: &Pat, qualifier: &str, out: &mut BTreeSet<String>) {
        match pat {
            Pat::Path(p) => {
                let parts: Vec<_> = p.path.segments.iter().collect();
                if parts.len() >= 2 && parts[parts.len() - 2].ident == qualifier {
                    out.insert(parts.last().unwrap().ident.to_string());
                }
            }
            Pat::TupleStruct(ts) => {
                let parts: Vec<_> = ts.path.segments.iter().collect();
                if parts.len() >= 2 && parts[parts.len() - 2].ident == qualifier {
                    out.insert(parts.last().unwrap().ident.to_string());
                }
            }
            Pat::Struct(st) => {
                let parts: Vec<_> = st.path.segments.iter().collect();
                if parts.len() >= 2 && parts[parts.len() - 2].ident == qualifier {
                    out.insert(parts.last().unwrap().ident.to_string());
                }
            }
            Pat::Or(or) => {
                for case in &or.cases {
                    visit_pat(case, qualifier, out);
                }
            }
            Pat::Paren(p) => visit_pat(&p.pat, qualifier, out),
            _ => {}
        }
    }

    struct MatchCollector<'a> {
        qualifier: &'a str,
        variants: BTreeSet<String>,
    }
    impl<'ast> Visit<'ast> for MatchCollector<'_> {
        fn visit_arm(&mut self, arm: &'ast syn::Arm) {
            visit_pat(&arm.pat, self.qualifier, &mut self.variants);
            visit::visit_arm(self, arm);
        }
    }

    let func = function(source, fn_name);
    let mut collector = MatchCollector {
        qualifier: enum_qualifier,
        variants: BTreeSet::new(),
    };
    collector.visit_item_fn(&func);
    collector.variants
}

fn missing_route_variants(
    declared: &BTreeSet<String>,
    classified: &BTreeSet<String>,
) -> Vec<String> {
    declared.difference(classified).cloned().collect()
}

#[test]
fn adm6_pat9_route_inventory_guard_rejects_unclassified_variant_and_accepts_exhaustive_match() {
    let enum_src = "enum DemoRoute { Alpha, Beta(u32), Gamma }";
    let declared = rust_enum_variants(enum_src, "DemoRoute");

    let incomplete_src = r#"
        fn classify_demo(r: &DemoRoute) -> u8 {
            use DemoRoute as R;
            match r {
                R::Alpha | R::Beta(_) => 1,
                _ => 0,
            }
        }
    "#;
    let incomplete_matched = collect_matched_enum_variants(incomplete_src, "classify_demo", "R");
    assert_eq!(
        missing_route_variants(&declared, &incomplete_matched),
        vec!["Gamma".to_owned()],
        "ADM-6/PAT-9 guard must catch missing route variant `Gamma`"
    );

    let complete_src = r#"
        fn classify_demo(r: &DemoRoute) -> u8 {
            use DemoRoute as R;
            match r {
                R::Alpha | R::Beta(_) | R::Gamma => 1,
            }
        }
    "#;
    let complete_matched = collect_matched_enum_variants(complete_src, "classify_demo", "R");
    assert!(
        missing_route_variants(&declared, &complete_matched).is_empty(),
        "ADM-6/PAT-9 guard must accept an exhaustive route match"
    );
}

#[test]
fn adm6_pat9_exhaustive_route_inventory_and_structural_coverage() {
    let repo_root = root();
    let posture_src =
        std::fs::read_to_string(repo_root.join("crates/sceneworks-core/src/admission/posture.rs"))
            .unwrap();
    let admission_mod_src =
        std::fs::read_to_string(repo_root.join("crates/sceneworks-worker/src/admission/mod.rs"))
            .unwrap();
    let image_routing_src = std::fs::read_to_string(
        repo_root.join("crates/sceneworks-worker/src/image_jobs/routing.rs"),
    )
    .unwrap();
    let video_mod_src =
        std::fs::read_to_string(repo_root.join("crates/sceneworks-worker/src/video_jobs/mod.rs"))
            .unwrap();
    let contracts_src =
        std::fs::read_to_string(repo_root.join("crates/sceneworks-core/src/contracts.rs")).unwrap();

    // 1. CANONICAL_ROUTE_INVENTORY covers every AdmissionRouteFamily variant 1-to-1.
    let declared_families = rust_enum_variants(&posture_src, "AdmissionRouteFamily");
    assert_eq!(
        declared_families.len(),
        crate::admission::CANONICAL_ROUTE_INVENTORY.len(),
        "CANONICAL_ROUTE_INVENTORY must cover every declared AdmissionRouteFamily"
    );
    let runtime_families: BTreeSet<String> = crate::admission::CANONICAL_ROUTE_INVENTORY
        .iter()
        .map(|(_, f)| format!("{f:?}"))
        .collect();
    assert_eq!(
        missing_route_variants(&declared_families, &runtime_families),
        Vec::<String>::new(),
        "CANONICAL_ROUTE_INVENTORY is missing AdmissionRouteFamily variants"
    );

    // 2. All 4 backend route enums (ImageRoute, CandleImageRoute, VideoRoute, CandleVideoRoute)
    //    are exhaustively classified even on platforms where the opposite backend is cfg'd out.
    for (label, enum_src, enum_name, fn_name, qualifier) in [
        (
            "ImageRoute",
            image_routing_src.as_str(),
            "ImageRoute",
            "classify_mlx_image_route_admission",
            "R",
        ),
        (
            "CandleImageRoute",
            image_routing_src.as_str(),
            "CandleImageRoute",
            "classify_candle_image_route_admission",
            "R",
        ),
        (
            "VideoRoute",
            video_mod_src.as_str(),
            "VideoRoute",
            "classify_mlx_video_route_admission",
            "R",
        ),
        (
            "CandleVideoRoute",
            video_mod_src.as_str(),
            "CandleVideoRoute",
            "classify_candle_video_route_admission",
            "R",
        ),
    ] {
        let declared = rust_enum_variants(enum_src, enum_name);
        assert!(
            !declared.is_empty(),
            "expected non-empty enum variants for {label}"
        );
        let classified = collect_matched_enum_variants(&admission_mod_src, fn_name, qualifier);
        let missing = missing_route_variants(&declared, &classified);
        assert!(
            missing.is_empty(),
            "ADM-6/PAT-9 violation: {fn_name} is missing {label} variants: {missing:?}"
        );
    }

    // 3. JobType classifier covers every declared JobType variant + every JobType::known_values().
    let declared_job_types: BTreeSet<String> = enum_variants(&contracts_src, "JobType")
        .into_keys()
        .collect();
    let classified_job_types =
        collect_matched_enum_variants(&admission_mod_src, "classify_job_type_admission", "JobType");
    let missing_job_types = missing_route_variants(&declared_job_types, &classified_job_types);
    assert!(
        missing_job_types.is_empty(),
        "ADM-6/PAT-9 violation: classify_job_type_admission is missing JobType variants: {missing_job_types:?}"
    );
    for &wire in sceneworks_core::contracts::JobType::known_values() {
        let job_type: sceneworks_core::contracts::JobType =
            serde_json::from_value(serde_json::Value::String(wire.to_owned()))
                .unwrap_or_else(|err| panic!("failed to parse JobType {wire:?}: {err}"));
        let disposition = crate::admission::classify_job_type_admission(&job_type);
        if let crate::admission::RouteAdmissionDisposition::NotRouted { reason } = disposition {
            assert_ne!(
                reason, "future non-exhaustive job type",
                "ADM-6 violation: JobType::{job_type:?} hit fallback arm"
            );
        }
    }
}

#[test]
fn sw7057_lane1_job_type_classification_is_exhaustive_and_matches_admission() {
    let repo_root = root();
    let contracts_src =
        std::fs::read_to_string(repo_root.join("crates/sceneworks-core/src/contracts.rs")).unwrap();
    let classification_src =
        std::fs::read_to_string(repo_root.join("crates/sceneworks-core/src/job_classification.rs"))
            .unwrap();

    // 1. Every declared JobType variant is explicitly matched in classify_job_type with no `_` arm.
    let declared_job_types: BTreeSet<String> = enum_variants(&contracts_src, "JobType")
        .into_keys()
        .collect();
    let classified_job_types =
        collect_matched_enum_variants(&classification_src, "classify_job_type", "JobType");
    let missing = missing_route_variants(&declared_job_types, &classified_job_types);
    assert!(
        missing.is_empty(),
        "LANE-1 violation: classify_job_type is missing JobType variants: {missing:?}"
    );

    // Verify no wildcard `_` arm hides future variants in classify_job_type.
    let classify_fn = function(&classification_src, "classify_job_type");
    struct WildcardFinder(bool);
    impl<'ast> Visit<'ast> for WildcardFinder {
        fn visit_arm(&mut self, arm: &'ast syn::Arm) {
            if matches!(arm.pat, Pat::Wild(_)) {
                self.0 = true;
            }
            visit::visit_arm(self, arm);
        }
    }
    let mut wildcard = WildcardFinder(false);
    wildcard.visit_item_fn(&classify_fn);
    assert!(
        !wildcard.0,
        "LANE-1 violation: classify_job_type must be exhaustive with no wildcard `_` arm"
    );

    // 2. Runtime parity with JobType::known_values() and classify_job_type_admission.
    let known = sceneworks_core::contracts::JobType::known_values();
    assert_eq!(
        sceneworks_core::job_classification::JOB_CLASSIFICATION_TABLE.len(),
        known.len(),
        "JOB_CLASSIFICATION_TABLE length must equal JobType::known_values()"
    );
    for &wire in known {
        let job_type: sceneworks_core::contracts::JobType =
            serde_json::from_value(serde_json::Value::String(wire.to_owned()))
                .unwrap_or_else(|err| panic!("failed to parse JobType {wire:?}: {err}"));
        let core_entry = sceneworks_core::job_classification::classify_job_type(&job_type);
        let worker_admission = crate::admission::classify_job_type_admission(&job_type);
        assert_eq!(
            core_entry
                .admission_owner
                .route_family_for_backend(cfg!(target_os = "macos")),
            worker_admission.family(),
            "LANE-1 / ADM-6 admission parity mismatch for JobType::{job_type:?}"
        );
    }

    // Unknown parity.
    let unknown = sceneworks_core::contracts::JobType::Unknown("future_unrecognized".to_owned());
    let core_unknown = sceneworks_core::job_classification::classify_job_type(&unknown);
    let worker_unknown = crate::admission::classify_job_type_admission(&unknown);
    assert_eq!(
        core_unknown
            .admission_owner
            .route_family_for_backend(cfg!(target_os = "macos")),
        worker_unknown.family()
    );

    // Cache-ownership parity for worker handlers audited in SW-7057.
    assert_eq!(
        sceneworks_core::job_classification::classify_job_type(
            &sceneworks_core::contracts::JobType::VectorGenerate
        )
        .cache_owner,
        sceneworks_core::job_classification::CacheOwner::SharedGeneratorCache
    );
    assert_eq!(
        sceneworks_core::job_classification::classify_job_type(
            &sceneworks_core::contracts::JobType::ImageDepth
        )
        .cache_owner,
        sceneworks_core::job_classification::CacheOwner::LaneManaged
    );
    assert_eq!(
        sceneworks_core::job_classification::classify_job_type(
            &sceneworks_core::contracts::JobType::ImageUpscale
        )
        .cache_owner,
        sceneworks_core::job_classification::CacheOwner::RouteDependent
    );
    assert_eq!(
        sceneworks_core::job_classification::classify_job_type(
            &sceneworks_core::contracts::JobType::TrainingCaption
        )
        .cache_owner,
        sceneworks_core::job_classification::CacheOwner::RouteDependent
    );

    // 3. image_jobs/events.rs no longer carries a bespoke tokio::select! / CancelJoinGuard loop.
    let events_src = std::fs::read_to_string(
        repo_root.join("crates/sceneworks-worker/src/image_jobs/events.rs"),
    )
    .unwrap();
    assert!(
        !events_src.contains("tokio::select!"),
        "LANE-4 violation: image_jobs/events.rs must delegate to StreamSupervisor-backed consumer"
    );
    assert!(
        !events_src.contains("CancelJoinGuard"),
        "LANE-4 violation: image_jobs/events.rs must use StreamSupervisor teardown, not CancelJoinGuard"
    );
}

/// AST helper returning whether `source` contains any Rust identifier reference, function
/// definition, `use` item, or macro path whose final segment equals `target` (ignoring comments
/// and string literals, and inspecting inactive `#[cfg(...)]` blocks).
fn ast_mentions_ident(source: &str, target: &str) -> bool {
    struct IdentFinder<'a> {
        target: &'a str,
        found: bool,
    }
    impl<'ast> Visit<'ast> for IdentFinder<'_> {
        fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) {
            if node.sig.ident == self.target {
                self.found = true;
            }
            visit::visit_item_fn(self, node);
        }
        fn visit_impl_item_fn(&mut self, node: &'ast syn::ImplItemFn) {
            if node.sig.ident == self.target {
                self.found = true;
            }
            visit::visit_impl_item_fn(self, node);
        }
        fn visit_path(&mut self, node: &'ast syn::Path) {
            if node.segments.iter().any(|seg| seg.ident == self.target) {
                self.found = true;
            }
            visit::visit_path(self, node);
        }
        fn visit_use_name(&mut self, node: &'ast syn::UseName) {
            if node.ident == self.target {
                self.found = true;
            }
            visit::visit_use_name(self, node);
        }
        fn visit_use_rename(&mut self, node: &'ast syn::UseRename) {
            if node.ident == self.target || node.rename == self.target {
                self.found = true;
            }
            visit::visit_use_rename(self, node);
        }
        fn visit_expr_method_call(&mut self, node: &'ast syn::ExprMethodCall) {
            if node.method == self.target {
                self.found = true;
            }
            visit::visit_expr_method_call(self, node);
        }
        fn visit_macro(&mut self, node: &'ast syn::Macro) {
            if node
                .path
                .segments
                .iter()
                .any(|seg| seg.ident == self.target)
            {
                self.found = true;
            }
            visit::visit_macro(self, node);
        }
    }
    let file = parse(source);
    let mut finder = IdentFinder {
        target,
        found: false,
    };
    finder.visit_file(&file);
    finder.found
}

/// AST helper returning whether `source` invokes a `select!` or `tokio::select!` macro.
fn ast_has_select_macro(source: &str) -> bool {
    struct SelectFinder(bool);
    impl<'ast> Visit<'ast> for SelectFinder {
        fn visit_macro(&mut self, node: &'ast syn::Macro) {
            if node
                .path
                .segments
                .last()
                .is_some_and(|seg| seg.ident == "select")
            {
                self.0 = true;
            }
            visit::visit_macro(self, node);
        }
    }
    let file = parse(source);
    let mut finder = SelectFinder(false);
    finder.visit_file(&file);
    finder.0
}

#[test]
fn sw7060_lane1_zero_bespoke_select_loops_in_migrated_image_detail_vector_lanes() {
    // Self-verifying negative controls: real AST macros/paths trip the guard; comments/strings do not.
    assert!(ast_has_select_macro(
        "async fn bad() { tokio::select! { _ = a() => {} } }"
    ));
    assert!(!ast_has_select_macro(
        "async fn ok() { /* tokio::select! {} */ let _ = \"tokio::select!\"; }"
    ));
    assert!(ast_mentions_ident(
        "fn bad() { let _ = CancelJoinGuard::new(c, t); }",
        "CancelJoinGuard"
    ));
    assert!(!ast_mentions_ident(
        "fn ok() { /* CancelJoinGuard */ let _ = \"CancelJoinGuard\"; }",
        "CancelJoinGuard"
    ));

    let repo_root = root();
    for (rel, required_consumer_fn) in [
        (
            "crates/sceneworks-worker/src/image_jobs/events.rs",
            "consume_image_gen_events",
        ),
        (
            "crates/sceneworks-worker/src/image_jobs/detail.rs",
            "consume_stream_events",
        ),
        (
            "crates/sceneworks-worker/src/vector_jobs.rs",
            "consume_stream_events",
        ),
    ] {
        let src = std::fs::read_to_string(repo_root.join(rel))
            .unwrap_or_else(|err| panic!("read {rel}: {err}"));
        assert!(
            !ast_has_select_macro(&src),
            "LANE-1/LANE-4 violation: {rel} must not carry a bespoke tokio::select! event loop"
        );
        assert!(
            !ast_mentions_ident(&src, "CancelJoinGuard"),
            "LANE-1/LANE-4 violation: {rel} must delegate teardown to StreamSupervisor, not CancelJoinGuard"
        );
        assert!(
            ast_mentions_ident(&src, required_consumer_fn),
            "LANE-1/LANE-4 violation: {rel} must route stream consumption through {required_consumer_fn}"
        );
    }
}

#[test]
fn sw7060_lane2_data_driven_image_route_resolver_is_wired_for_image_and_detail() {
    // Negative control: comment-only mention does not satisfy wiring.
    assert!(!ast_mentions_ident(
        "fn stub() { /* DataDrivenImageRouteResolver */ let _ = \"DataDrivenImageRouteResolver\"; }",
        "DataDrivenImageRouteResolver"
    ));
    assert!(ast_mentions_ident(
        "fn wired() { let _ = DataDrivenImageRouteResolver::for_runtime(); }",
        "DataDrivenImageRouteResolver"
    ));

    let repo_root = root();
    // 1. Route resolver trait implementation exists on DataDrivenImageRouteResolver.
    let resolver_src = std::fs::read_to_string(
        repo_root.join("crates/sceneworks-worker/src/generation_lane/route_resolver.rs"),
    )
    .unwrap();
    let resolver_file = parse(&resolver_src);
    let has_trait_impl = resolver_file.items.iter().any(|item| match item {
        Item::Impl(imp) => {
            let trait_matches = imp.trait_.as_ref().is_some_and(|(_, path, _)| {
                path.segments
                    .last()
                    .is_some_and(|seg| seg.ident == "RouteResolver")
            });
            let self_ty_matches = imp
                .self_ty
                .to_token_stream()
                .to_string()
                .contains("DataDrivenImageRouteResolver");
            trait_matches && self_ty_matches
        }
        _ => false,
    });
    assert!(
        has_trait_impl,
        "LANE-2 violation: DataDrivenImageRouteResolver must implement RouteResolver"
    );

    // 2. Active image, detail, routing, and adapter entrypoints wire DataDrivenImageRouteResolver.
    for rel in [
        "crates/sceneworks-worker/src/image_jobs.rs",
        "crates/sceneworks-worker/src/image_jobs/detail.rs",
        "crates/sceneworks-worker/src/image_jobs/routing.rs",
        "crates/sceneworks-worker/src/generation_lane/image_adapter.rs",
    ] {
        let src = std::fs::read_to_string(repo_root.join(rel))
            .unwrap_or_else(|err| panic!("read {rel}: {err}"));
        assert!(
            ast_mentions_ident(&src, "DataDrivenImageRouteResolver"),
            "LANE-2 violation: {rel} must wire DataDrivenImageRouteResolver"
        );
    }
}

#[test]
fn sw7060_lane3_deleted_preview_scan_and_manual_pool_bookkeeping() {
    // Self-verifying negative controls for AST ident checks.
    assert!(ast_mentions_ident(
        "async fn gate_with_evict_reclaim() {}",
        "gate_with_evict_reclaim"
    ));
    assert!(ast_mentions_ident(
        "#[cfg(feature = \"backend-candle\")] fn bad() { crate::vram_gate::note_loaded_peak(\"0\", 4.0); }",
        "note_loaded_peak"
    ));
    assert!(!ast_mentions_ident(
        "fn ok() { /* gate_with_evict_reclaim note_loaded_peak */ let _ = \"note_loaded_peak\"; }",
        "note_loaded_peak"
    ));

    let repo_root = root();
    let worker_src = repo_root.join("crates/sceneworks-worker/src");

    // 1. Retired source-scan preview guard file is deleted and removed from lib.rs AST.
    assert!(
        !worker_src.join("candle_preview_wiring_tests.rs").exists(),
        "LANE-3 violation: candle_preview_wiring_tests.rs must remain deleted"
    );
    let lib_src = std::fs::read_to_string(worker_src.join("lib.rs")).unwrap();
    let lib_file = parse(&lib_src);
    let has_retired_mod = lib_file
        .items
        .iter()
        .any(|item| matches!(item, Item::Mod(m) if m.ident == "candle_preview_wiring_tests"));
    assert!(
        !has_retired_mod,
        "LANE-3 violation: lib.rs must not declare mod candle_preview_wiring_tests"
    );

    // 2. Zero gate_with_evict_reclaim definitions/calls/imports anywhere in sceneworks-worker/src/.
    let mut evict_reclaim_hits = Vec::new();
    for path in rust_sources(&worker_src) {
        let src = std::fs::read_to_string(&path).unwrap();
        if ast_mentions_ident(&src, "gate_with_evict_reclaim") {
            evict_reclaim_hits.push(path);
        }
    }
    assert!(
        evict_reclaim_hits.is_empty(),
        "LANE-3 violation: gate_with_evict_reclaim must be deleted from sceneworks-worker/src/: {evict_reclaim_hits:?}"
    );

    // 3. Zero note_loaded_peak calls/imports anywhere in sceneworks-worker/src/image_jobs/.
    let mut note_peak_hits = Vec::new();
    for path in rust_sources(&worker_src.join("image_jobs")) {
        let src = std::fs::read_to_string(&path).unwrap();
        if ast_mentions_ident(&src, "note_loaded_peak") {
            note_peak_hits.push(path);
        }
    }
    assert!(
        note_peak_hits.is_empty(),
        "LANE-3 violation: image_jobs/ must not call manual note_loaded_peak: {note_peak_hits:?}"
    );

    // 4. Shared residency owner lives in generator_cache.rs + admission/budget.rs.
    let cache_src = std::fs::read_to_string(worker_src.join("generator_cache.rs")).unwrap();
    assert!(
        ast_mentions_ident(&cache_src, "record_cached_generator_residency_bytes"),
        "LANE-3 violation: generator_cache.rs must own residency high-water recording"
    );
    let budget_src = std::fs::read_to_string(worker_src.join("admission/budget.rs")).unwrap();
    assert!(
        ast_mentions_ident(&budget_src, "probe_with_evict_reclaim")
            && ast_mentions_ident(&budget_src, "record_cached_generator_residency_bytes"),
        "LANE-3 violation: admission/budget.rs must own probe_with_evict_reclaim and cache residency tracking"
    );
}

#[test]
fn sw7060_lane4_migrated_writers_use_attempt_owned_staging() {
    // Negative control: unstaged writer fails the AST staging symbol check.
    assert!(!ast_mentions_ident(
        "fn write_direct(p: &Path) { std::fs::write(p, b\"png\").unwrap(); }",
        "AttemptOutputStager"
    ));

    let repo_root = root();
    for (rel, required_symbols) in [
        (
            "crates/sceneworks-worker/src/image_jobs.rs",
            &["AttemptOutputStager", "write_image_asset_staged"][..],
        ),
        (
            "crates/sceneworks-worker/src/image_jobs/detail.rs",
            &["AttemptOutputStager", "prepare_staged_target"][..],
        ),
        (
            "crates/sceneworks-worker/src/vector_jobs.rs",
            &["AttemptOutputStager", "prepare_staged_target"][..],
        ),
        (
            "crates/sceneworks-worker/src/image_jobs/moss.rs",
            &["prepare_staged_target", "STAGED_MEDIA_PATH_KEY"][..],
        ),
        (
            "crates/sceneworks-worker/src/generation_lane/image_adapter.rs",
            &["STAGED_MEDIA_PATH_KEY", "write_image_asset_staged"][..],
        ),
    ] {
        let src = std::fs::read_to_string(repo_root.join(rel))
            .unwrap_or_else(|err| panic!("read {rel}: {err}"));
        for &sym in required_symbols {
            assert!(
                ast_mentions_ident(&src, sym),
                "LANE-4 violation: migrated writer {rel} must route outputs through attempt-owned staging ({sym})"
            );
        }
    }
}

#[test]
fn sw7062_lane1_zero_bespoke_select_or_cancel_join_guard_in_video_sensenova_upscale() {
    let repo_root = root();
    for (rel, required_supervision_sym) in [
        (
            "crates/sceneworks-worker/src/video_jobs/wan.rs",
            "consume_stream_events",
        ),
        (
            "crates/sceneworks-worker/src/video_jobs/minimax_h3.rs",
            "StreamSupervisor",
        ),
        (
            "crates/sceneworks-worker/src/sensenova_jobs.rs",
            "consume_stream_events",
        ),
        (
            "crates/sceneworks-worker/src/upscale_jobs.rs",
            "consume_stream_events",
        ),
    ] {
        let src = std::fs::read_to_string(repo_root.join(rel))
            .unwrap_or_else(|err| panic!("read {rel}: {err}"));
        assert!(
            !ast_has_select_macro(&src),
            "SW-7062 / LANE-1 violation: {rel} must not carry a bespoke tokio::select! loop"
        );
        assert!(
            !ast_mentions_ident(&src, "CancelJoinGuard"),
            "SW-7062 / LANE-1 violation: {rel} must delegate teardown to StreamSupervisor, not CancelJoinGuard"
        );
        assert!(
            ast_mentions_ident(&src, required_supervision_sym),
            "SW-7062 / LANE-1 violation: {rel} must route supervision through {required_supervision_sym}"
        );
    }
}

#[test]
fn sw7062_lane2_data_driven_modality_route_resolvers_wired() {
    let repo_root = root();
    let resolver_src = std::fs::read_to_string(
        repo_root.join("crates/sceneworks-worker/src/generation_lane/modality_resolvers.rs"),
    )
    .unwrap();
    let resolver_file = parse(&resolver_src);
    for resolver_ty in [
        "DataDrivenVideoRouteResolver",
        "DataDrivenSenseNovaRouteResolver",
        "DataDrivenUpscaleRouteResolver",
    ] {
        let has_trait_impl = resolver_file.items.iter().any(|item| match item {
            Item::Impl(imp) => {
                let trait_matches = imp.trait_.as_ref().is_some_and(|(_, path, _)| {
                    path.segments
                        .last()
                        .is_some_and(|seg| seg.ident == "RouteResolver")
                });
                let self_ty_matches = imp
                    .self_ty
                    .to_token_stream()
                    .to_string()
                    .contains(resolver_ty);
                trait_matches && self_ty_matches
            }
            _ => false,
        });
        assert!(
            has_trait_impl,
            "SW-7062 / LANE-2 violation: {resolver_ty} must implement RouteResolver"
        );
    }

    for (rel, resolver_ty) in [
        (
            "crates/sceneworks-worker/src/video_jobs/mod.rs",
            "DataDrivenVideoRouteResolver",
        ),
        (
            "crates/sceneworks-worker/src/video_jobs/seedvr2.rs",
            "DataDrivenVideoRouteResolver",
        ),
        (
            "crates/sceneworks-worker/src/sensenova_jobs.rs",
            "DataDrivenSenseNovaRouteResolver",
        ),
        (
            "crates/sceneworks-worker/src/upscale_jobs.rs",
            "DataDrivenUpscaleRouteResolver",
        ),
    ] {
        let src = std::fs::read_to_string(repo_root.join(rel))
            .unwrap_or_else(|err| panic!("read {rel}: {err}"));
        assert!(
            ast_mentions_ident(&src, resolver_ty) && ast_mentions_ident(&src, "GenerationLane"),
            "SW-7062 / LANE-2 violation: {rel} must plan through GenerationLane + {resolver_ty}"
        );
    }
}

#[test]
fn sw7062_lane4_and_pipe16_video_sensenova_upscale_staging_and_terminal_chunk() {
    let repo_root = root();
    for (rel, required_symbols) in [
        (
            "crates/sceneworks-worker/src/video_jobs/mod.rs",
            &[
                "AttemptOutputStager",
                "StagedAssetAttemptPublisher",
                "attach_staged_video_paths",
                "deliver_terminal_chunk",
            ][..],
        ),
        (
            "crates/sceneworks-worker/src/video_jobs/seedvr2.rs",
            &[
                "AttemptOutputStager",
                "StagedAssetAttemptPublisher",
                "attach_staged_video_paths",
                "deliver_terminal_chunk",
            ][..],
        ),
        (
            "crates/sceneworks-worker/src/video_jobs/wan.rs",
            &["TerminalChunkCollector", "emit_terminal_chunk"][..],
        ),
        (
            "crates/sceneworks-worker/src/sensenova_jobs.rs",
            &["AttemptOutputStager", "StagedAssetAttemptPublisher"][..],
        ),
        (
            "crates/sceneworks-worker/src/upscale_jobs.rs",
            &["AttemptOutputStager", "StagedAssetAttemptPublisher"][..],
        ),
    ] {
        let src = std::fs::read_to_string(repo_root.join(rel))
            .unwrap_or_else(|err| panic!("read {rel}: {err}"));
        for &sym in required_symbols {
            assert!(
                ast_mentions_ident(&src, sym),
                "SW-7062 / LANE-4 / PIPE-16 violation: {rel} must wire {sym}"
            );
        }
    }

    // Legacy bespoke Seedvr2OutputGuard is deleted in favor of AttemptOutputStager.
    let seedvr2_src = std::fs::read_to_string(
        repo_root.join("crates/sceneworks-worker/src/video_jobs/seedvr2.rs"),
    )
    .unwrap();
    assert!(
        !ast_mentions_ident(&seedvr2_src, "Seedvr2OutputGuard"),
        "SW-7062 / LANE-4 violation: Seedvr2OutputGuard must remain deleted from video_jobs/seedvr2.rs"
    );
}

#[test]
fn sw7063_lane3_zero_note_loaded_peak_anywhere_in_worker_src() {
    // Negative control: AST ident check trips on a real note_loaded_peak call or import.
    assert!(ast_mentions_ident(
        "fn bad() { crate::admission::budget::note_loaded_peak(\"0\", 8.0); }",
        "note_loaded_peak"
    ));
    assert!(!ast_mentions_ident(
        "fn ok() { /* note_loaded_peak */ let _ = \"note_loaded_peak\"; }",
        "note_loaded_peak"
    ));

    let worker_src = root().join("crates/sceneworks-worker/src");
    let mut hits = Vec::new();
    for path in rust_sources(&worker_src) {
        if path.ends_with("architecture_structural_tests.rs") {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap();
        if ast_mentions_ident(&src, "note_loaded_peak")
            || ast_mentions_ident(&src, "reclaimable_pool_store")
        {
            hits.push(path);
        }
    }
    assert!(
        hits.is_empty(),
        "SW-7063 / LANE-3 violation: note_loaded_peak and reclaimable_pool_store must be completely deleted from sceneworks-worker/src/: {hits:?}"
    );
}

#[test]
fn sw7063_audio_and_lane_hooks_supervision_resolver_and_staging_wiring() {
    let repo_root = root();

    // 1. DataDrivenAudioRouteResolver implements RouteResolver in modality_resolvers.rs.
    let resolver_src = std::fs::read_to_string(
        repo_root.join("crates/sceneworks-worker/src/generation_lane/modality_resolvers.rs"),
    )
    .unwrap();
    let resolver_file = parse(&resolver_src);
    let has_audio_resolver_impl = resolver_file.items.iter().any(|item| match item {
        Item::Impl(imp) => {
            let trait_matches = imp.trait_.as_ref().is_some_and(|(_, path, _)| {
                path.segments
                    .last()
                    .is_some_and(|seg| seg.ident == "RouteResolver")
            });
            let self_ty_matches = imp
                .self_ty
                .to_token_stream()
                .to_string()
                .contains("DataDrivenAudioRouteResolver");
            trait_matches && self_ty_matches
        }
        _ => false,
    });
    assert!(
        has_audio_resolver_impl,
        "SW-7063 / LANE-2 violation: DataDrivenAudioRouteResolver must implement RouteResolver"
    );

    // 2. Audio + YuE2 + transcription + depth + segment carry zero bespoke watch pumps,
    //    zero run_blocking_with_heartbeat*, zero CancelJoinGuard, and zero tokio::select!.
    for (rel, required_symbols) in [
        (
            "crates/sceneworks-worker/src/audio_jobs.rs",
            &[
                "GenerationLane",
                "DataDrivenAudioRouteResolver",
                "consume_stream_events",
                "AttemptOutputStager",
                "StagedAssetAttemptPublisher",
            ][..],
        ),
        (
            "crates/sceneworks-worker/src/yue2_jobs.rs",
            &[
                "GenerationLane",
                "DataDrivenAudioRouteResolver",
                "consume_stream_events",
                "AttemptOutputStager",
                "StagedAssetAttemptPublisher",
            ][..],
        ),
        (
            "crates/sceneworks-worker/src/yue2_transcription.rs",
            &["consume_stream_events"][..],
        ),
        (
            "crates/sceneworks-worker/src/depth_jobs.rs",
            &[
                "supervise_single_shot_task",
                "AttemptOutputStager",
                "commit_staged_lane_hooks_result",
            ][..],
        ),
        (
            "crates/sceneworks-worker/src/segment_jobs.rs",
            &[
                "supervise_single_shot_task",
                "AttemptOutputStager",
                "commit_staged_lane_hooks_result",
            ][..],
        ),
        (
            "crates/sceneworks-worker/src/upscale_jobs.rs",
            &[
                "supervise_single_shot_task",
                "AttemptOutputStager",
                "StagedAssetAttemptPublisher",
            ][..],
        ),
        (
            "crates/sceneworks-worker/src/dlss5_jobs.rs",
            &["AttemptOutputStager", "commit_staged_lane_hooks_result"][..],
        ),
    ] {
        let src = std::fs::read_to_string(repo_root.join(rel))
            .unwrap_or_else(|err| panic!("read {rel}: {err}"));
        for &sym in required_symbols {
            assert!(
                ast_mentions_ident(&src, sym),
                "SW-7063 violation: {rel} must wire {sym}"
            );
        }
        if rel != "crates/sceneworks-worker/src/dlss5_jobs.rs" {
            assert!(
                !ast_has_select_macro(&src),
                "SW-7063 violation: {rel} must not carry a bespoke tokio::select! loop"
            );
            assert!(
                !ast_mentions_ident(&src, "CancelJoinGuard"),
                "SW-7063 violation: {rel} must not use CancelJoinGuard"
            );
            assert!(
                !ast_mentions_ident(&src, "run_blocking_with_heartbeat"),
                "SW-7063 violation: {rel} must use StreamSupervisor/consume_stream_events, not run_blocking_with_heartbeat"
            );
            assert!(
                !ast_mentions_ident(&src, "run_blocking_with_heartbeat_keeping_ok"),
                "SW-7063 violation: {rel} must use StreamSupervisor/consume_stream_events with keep_ok_on_late_cancel"
            );
            assert!(
                !ast_mentions_ident(&src, "watch"),
                "SW-7063 violation: {rel} must not use bespoke tokio::sync::watch progress pumps"
            );
        }
    }
}

#[test]
fn sw7063_utility_dispatch_matches_job_classification_table_exhaustively() {
    use sceneworks_core::contracts::JobType;
    use sceneworks_core::job_classification::{classify_job_type, JOB_CLASSIFICATION_TABLE};

    let dispatch_src =
        std::fs::read_to_string(root().join("crates/sceneworks-worker/src/utility_dispatch.rs"))
            .unwrap();
    let dispatch_file = parse(&dispatch_src);

    // Collect every `JobType::<Variant>` pattern matched in a given function's body.
    fn collect_matched_job_types(
        file: &syn::File,
        fn_name: &str,
    ) -> std::collections::BTreeSet<String> {
        struct PatCollector(std::collections::BTreeSet<String>);
        impl<'ast> Visit<'ast> for PatCollector {
            fn visit_pat(&mut self, node: &'ast syn::Pat) {
                match node {
                    syn::Pat::Path(pat_path) => {
                        let segs: Vec<String> = pat_path
                            .path
                            .segments
                            .iter()
                            .map(|seg| seg.ident.to_string())
                            .collect();
                        if segs.len() >= 2 && segs[segs.len() - 2] == "JobType" {
                            self.0.insert(segs[segs.len() - 1].clone());
                        }
                    }
                    syn::Pat::TupleStruct(ts) => {
                        let segs: Vec<String> = ts
                            .path
                            .segments
                            .iter()
                            .map(|seg| seg.ident.to_string())
                            .collect();
                        if segs.len() >= 2 && segs[segs.len() - 2] == "JobType" {
                            self.0.insert(segs[segs.len() - 1].clone());
                        }
                    }
                    _ => {}
                }
                visit::visit_pat(self, node);
            }
        }
        let target_fn = file
            .items
            .iter()
            .find_map(|item| match item {
                Item::Fn(f) if f.sig.ident == fn_name => Some(f),
                _ => None,
            })
            .unwrap_or_else(|| panic!("function {fn_name} not found in utility_dispatch.rs"));
        let mut collector = PatCollector(std::collections::BTreeSet::new());
        collector.visit_item_fn(target_fn);
        collector.0
    }

    let expected_variants: std::collections::BTreeSet<String> = JobType::known_values()
        .iter()
        .map(|wire| {
            wire.split('_')
                .map(|part| {
                    let mut chars = part.chars();
                    match chars.next() {
                        Some(first) => {
                            let mut s = first.to_ascii_uppercase().to_string();
                            s.push_str(chars.as_str());
                            s
                        }
                        None => String::new(),
                    }
                })
                .collect::<String>()
        })
        .collect();
    assert_eq!(expected_variants.len(), 44);

    let dispatch_variants = collect_matched_job_types(&dispatch_file, "dispatch_utility_job");
    assert_eq!(
        dispatch_variants, expected_variants,
        "SW-7063 violation: dispatch_utility_job must explicitly match all 44 concrete JobType variants"
    );

    let mut binding_variants = collect_matched_job_types(&dispatch_file, "dispatch_binding");
    assert!(
        binding_variants.remove("Unknown"),
        "SW-7063 violation: dispatch_binding must explicitly match JobType::Unknown(_)"
    );
    assert_eq!(
        binding_variants, expected_variants,
        "SW-7063 violation: dispatch_binding must explicitly match all 44 concrete JobType variants"
    );

    // 100% runtime parity across all 44 known variants + Unknown(_).
    for &(wire, table_entry) in JOB_CLASSIFICATION_TABLE {
        let jt: JobType =
            serde_json::from_value(serde_json::Value::String(wire.to_owned())).unwrap();
        let binding = crate::utility_dispatch::dispatch_binding(&jt);
        assert_eq!(
            binding.classification(),
            table_entry,
            "utility_dispatch::dispatch_binding disagrees with JOB_CLASSIFICATION_TABLE for {wire}"
        );
    }
    let unknown = JobType::Unknown("sw7063_unknown_probe".into());
    assert_eq!(
        crate::utility_dispatch::dispatch_binding(&unknown).classification(),
        classify_job_type(&unknown)
    );
}

// ---------------------------------------------------------------------------
// SW-7064 / LANE-5: Single platform backend boundary in `inference_runtime`
// ---------------------------------------------------------------------------

const LANE5_PLATFORM_BACKEND_CRATES: &[&str] = &[
    "runtime_macos",
    "runtime_cuda",
    "runtime_cpu",
    "runtime_ios",
    "mlx_rs",
];

fn lane5_direct_backend_crate_references(source: &str) -> Vec<String> {
    fn scan(tokens: proc_macro2::TokenStream, hits: &mut BTreeSet<String>) {
        use proc_macro2::TokenTree;
        for token in tokens {
            match token {
                TokenTree::Ident(ident) => {
                    let raw = ident.to_string();
                    let name = raw.strip_prefix("r#").unwrap_or(&raw);
                    if LANE5_PLATFORM_BACKEND_CRATES.contains(&name) {
                        hits.insert(name.to_owned());
                    }
                }
                TokenTree::Group(group) => scan(group.stream(), hits),
                _ => {}
            }
        }
    }

    let file = parse(source);
    let mut hits = BTreeSet::new();
    scan(file.into_token_stream(), &mut hits);
    hits.into_iter().collect()
}

#[test]
fn sw7064_lane5_backend_boundary_guard_rejects_direct_refs_and_accepts_facade() {
    for violating in [
        "use runtime_macos::utilities::face::FaceAnalysis;",
        "use runtime_cuda::calibration::flux::FluxEdit;",
        "use mlx_rs::Array;",
        "fn clear() { mlx_rs::memory::clear_cache(); }",
        "#[cfg(all(not(target_os = \"macos\"), feature = \"backend-candle\"))] fn probe() { let _ = runtime_cuda::catalog(); }",
        "extern crate runtime_macos as rt;",
        "fn mac() { println!(\"{}\", runtime_macos::PLATFORM); }",
    ] {
        assert!(
            !lane5_direct_backend_crate_references(violating).is_empty(),
            "SW-7064 / LANE-5 guard must reject `{violating}`"
        );
    }

    let clean = r#"
        // Direct references to runtime_macos, runtime_cuda, and mlx_rs live only in inference_runtime.
        use crate::inference_runtime::{self, converters, memory_helpers, utilities, MediaImage};
        #[cfg(target_os = "macos")]
        use crate::inference_runtime::mlx::Array;
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        use crate::inference_runtime::cuda::calibration::flux::FluxEdit;

        fn helper() -> &'static str {
            crate::inference_runtime::clear_backend_cache_for_production();
            "runtime_cuda::attention::SHARED_ATTENTION_ROUTING / mlx_rs:memory"
        }
    "#;
    assert!(
        lane5_direct_backend_crate_references(clean).is_empty(),
        "SW-7064 / LANE-5 guard must accept crate::inference_runtime facades, comments, and string literals"
    );
}

#[test]
fn sw7064_lane5_only_inference_runtime_references_platform_backend_crates() {
    let repo_root = root();
    let allowed_boundary: BTreeSet<&str> = [
        "crates/sceneworks-worker/src/inference_runtime.rs",
        "crates/sceneworks-worker/src/inference_runtime/mlx.rs",
        "crates/sceneworks-worker/src/inference_runtime/cuda.rs",
        "crates/sceneworks-worker/src/architecture_structural_tests.rs",
    ]
    .into_iter()
    .collect();

    let mut offenders = Vec::new();
    for dir in [
        repo_root.join("crates/sceneworks-worker/src"),
        repo_root.join("crates/sceneworks-worker/tests/studies"),
    ] {
        for path in rust_sources(&dir) {
            let rel = path
                .strip_prefix(&repo_root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            if allowed_boundary.contains(rel.as_str()) {
                continue;
            }
            let source = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("read {rel}: {error}"));
            let hits = lane5_direct_backend_crate_references(&source);
            if !hits.is_empty() {
                offenders.push(format!("{rel}: {}", hits.join(", ")));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "SW-7064 / LANE-5 violation: direct platform backend crate references (`runtime_macos`, \
         `runtime_cuda`, `mlx_rs`) must live exclusively in `inference_runtime.rs` and \
         `inference_runtime/{{mlx,cuda}}.rs`:\n{offenders:#?}"
    );

    // Cross-boundary hygiene inside `inference_runtime/`:
    // - `none.rs` must reference zero backend crates (already covered above, double-checked here).
    // - `mlx.rs` must not reference `runtime_cuda`.
    // - `cuda.rs` must not reference `runtime_macos` or `mlx_rs`.
    let mlx_src = std::fs::read_to_string(
        repo_root.join("crates/sceneworks-worker/src/inference_runtime/mlx.rs"),
    )
    .unwrap();
    let mlx_hits = lane5_direct_backend_crate_references(&mlx_src);
    assert!(
        !mlx_hits.iter().any(|hit| hit == "runtime_cuda"),
        "SW-7064 / LANE-5 violation: inference_runtime/mlx.rs must not reference runtime_cuda: {mlx_hits:?}"
    );

    let cuda_src = std::fs::read_to_string(
        repo_root.join("crates/sceneworks-worker/src/inference_runtime/cuda.rs"),
    )
    .unwrap();
    let cuda_hits = lane5_direct_backend_crate_references(&cuda_src);
    assert!(
        !cuda_hits
            .iter()
            .any(|hit| hit == "runtime_macos" || hit == "mlx_rs"),
        "SW-7064 / LANE-5 violation: inference_runtime/cuda.rs must not reference runtime_macos or mlx_rs: {cuda_hits:?}"
    );
}

fn cargo_metadata_transitive_closure(
    manifest_path: &Path,
    extra_args: &[&str],
    root_package_name: &str,
) -> BTreeSet<String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut command = std::process::Command::new(cargo);
    command
        .arg("metadata")
        .arg("--manifest-path")
        .arg(manifest_path)
        .arg("--format-version")
        .arg("1")
        .arg("--locked");
    command.args(extra_args);
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("failed to run cargo metadata: {error}"));
    assert!(
        output.status.success(),
        "cargo metadata {extra_args:?} failed ({:?}):\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("valid cargo metadata JSON");

    let mut id_to_name: BTreeMap<String, String> = BTreeMap::new();
    let mut root_id = None;
    for package in metadata["packages"]
        .as_array()
        .expect("metadata.packages array")
    {
        let id = package["id"].as_str().expect("package.id").to_owned();
        let name = package["name"].as_str().expect("package.name").to_owned();
        if name == root_package_name {
            root_id = Some(id.clone());
        }
        id_to_name.insert(id, name);
    }
    let root_id = root_id.unwrap_or_else(|| {
        panic!("package `{root_package_name}` missing from cargo metadata {extra_args:?}")
    });

    let mut adj: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for node in metadata["resolve"]["nodes"]
        .as_array()
        .expect("metadata.resolve.nodes array")
    {
        let id = node["id"].as_str().expect("node.id").to_owned();
        let mut deps = Vec::new();
        if let Some(node_deps) = node["deps"].as_array() {
            for dep in node_deps {
                if let Some(pkg) = dep["pkg"].as_str() {
                    deps.push(pkg.to_owned());
                }
            }
        }
        if let Some(legacy_deps) = node["dependencies"].as_array() {
            for pkg in legacy_deps {
                if let Some(pkg) = pkg.as_str() {
                    deps.push(pkg.to_owned());
                }
            }
        }
        adj.insert(id, deps);
    }

    let mut visited_ids = BTreeSet::new();
    let mut stack = vec![root_id];
    while let Some(id) = stack.pop() {
        if !visited_ids.insert(id.clone()) {
            continue;
        }
        if let Some(neighbors) = adj.get(&id) {
            for next in neighbors {
                if !visited_ids.contains(next) {
                    stack.push(next.clone());
                }
            }
        }
    }

    visited_ids
        .into_iter()
        .filter_map(|id| id_to_name.get(&id).cloned())
        .collect()
}

#[test]
fn sw7065_lane6_api_only_dependency_graph_excludes_worker_and_inference_crates() {
    let api_manifest = root().join("apps/rust-api/Cargo.toml");
    let forbidden: BTreeSet<&str> = [
        "sceneworks-worker",
        "runtime-macos",
        "runtime-cuda",
        "runtime-cpu",
        "runtime-ios",
        "mlx-rs",
        "pmetal-mlx-rs",
        "pmetal-mlx-sys",
        "ort",
        "ort-sys",
        "candle-core",
        "mlx-gen-catalog",
        "candle-gen-catalog",
    ]
    .into_iter()
    .collect();

    for (label, extra_args) in [
        (
            "API-only (--no-default-features)",
            &["--no-default-features"][..],
        ),
        (
            "API-only + embed-web (--no-default-features --features embed-web)",
            &["--no-default-features", "--features", "embed-web"][..],
        ),
    ] {
        let api_closure =
            cargo_metadata_transitive_closure(&api_manifest, extra_args, "sceneworks-rust-api");
        assert!(
            api_closure.contains("sceneworks-core"),
            "{label}: sceneworks-rust-api must depend on sceneworks-core"
        );
        let leaked: Vec<_> = api_closure
            .iter()
            .filter(|name| forbidden.contains(name.as_str()))
            .cloned()
            .collect();
        assert!(
            leaked.is_empty(),
            "SW-7065 / LANE-6 violation in {label}: API-only transitive graph leaked worker/inference crates: {leaked:?}"
        );

        let core_closure =
            cargo_metadata_transitive_closure(&api_manifest, extra_args, "sceneworks-core");
        let core_leaked: Vec<_> = core_closure
            .iter()
            .filter(|name| forbidden.contains(name.as_str()))
            .cloned()
            .collect();
        assert!(
            core_leaked.is_empty(),
            "SW-7065 / LANE-6 violation in {label}: sceneworks-core leaked worker/inference crates: {core_leaked:?}"
        );
    }

    // Conversely, the default desktop sidecar composition MUST explicitly include `sceneworks-worker`.
    let desktop_closure =
        cargo_metadata_transitive_closure(&api_manifest, &[], "sceneworks-rust-api");
    assert!(
        desktop_closure.contains("sceneworks-worker"),
        "SW-7065 / M7 violation: default sceneworks-rust-api desktop profile must compose sceneworks-worker"
    );
}

#[test]
fn sw7065_lane6_desktop_sidecar_composition_preserves_m7_modes() {
    let repo_root = root();

    // 1. Only the explicit Group (b) desktop composition root production files in `apps/rust-api/src/`
    //    may reference `sceneworks_worker`. All Group (a) validation/admission/metadata/pure helpers
    //    live in `sceneworks-core`.
    let allowed_prod_composition_files: BTreeSet<&str> = [
        "apps/rust-api/src/lib.rs",
        "apps/rust-api/src/main.rs",
        "apps/rust-api/src/models/catalog.rs",
        "apps/rust-api/src/saved_voices.rs",
        "apps/rust-api/src/server.rs",
    ]
    .into_iter()
    .collect();
    let mut non_composition_prod_refs = Vec::new();
    for path in rust_sources(&repo_root.join("apps/rust-api/src")) {
        let rel = path
            .strip_prefix(&repo_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if rel.starts_with("apps/rust-api/src/tests/")
            || rel.contains("/tests/")
            || allowed_prod_composition_files.contains(rel.as_str())
        {
            continue;
        }
        let source = std::fs::read_to_string(&path).unwrap();
        let refs = worker_paths(&source);
        if !refs.is_empty() {
            non_composition_prod_refs.push(format!("{rel}: {refs:?}"));
        }
    }
    assert!(
        non_composition_prod_refs.is_empty(),
        "SW-7065 / LANE-6 violation: production API files outside the desktop composition root \
         must not reference `sceneworks_worker`:\n{non_composition_prod_refs:#?}"
    );

    // 2. Verify all 5 M7 modes remain explicitly composed in the desktop entrypoints while
    //    carrying explicit `not(feature = "worker")` API-only refusal boundaries.
    let main_src = std::fs::read_to_string(repo_root.join("apps/rust-api/src/main.rs")).unwrap();
    for required in [
        "--flux3-training-config-witness",
        "sceneworks_core::training_engine::flux3_training_config_witness",
        "sceneworks_worker::iris_rank_entry()",
        "SCENEWORKS_GPU_CHECK",
        "SCENEWORKS_WORKER_ONLY",
        "sceneworks_worker::run_on_worker_entry_thread",
        "#[cfg(feature = \"worker\")]",
        "#[cfg(not(feature = \"worker\"))]",
    ] {
        assert!(
            main_src.contains(required),
            "SW-7065 / M7: apps/rust-api/src/main.rs missing `{required}`"
        );
    }

    let lib_src = std::fs::read_to_string(repo_root.join("apps/rust-api/src/lib.rs")).unwrap();
    for required in [
        "pub fn gpu_check()",
        "sceneworks_worker::metal_preflight()",
        "sceneworks_worker::cuda_preflight()",
        "async fn spawn_inprocess_utility_worker",
        "#[cfg(feature = \"worker\")]",
        "#[cfg(not(feature = \"worker\"))]",
    ] {
        assert!(
            lib_src.contains(required),
            "SW-7065 / M7: apps/rust-api/src/lib.rs missing `{required}`"
        );
    }

    let server_src =
        std::fs::read_to_string(repo_root.join("apps/rust-api/src/server.rs")).unwrap();
    for required in [
        "pub async fn run_worker()",
        "sceneworks_worker::run()",
        "SCENEWORKS_RUN_UTILITY_INPROCESS=true requires an embedded worker build",
        "SCENEWORKS_WORKER_ONLY=1 requires an embedded worker build",
    ] {
        assert!(
            server_src.contains(required),
            "SW-7065 / M7: apps/rust-api/src/server.rs missing `{required}`"
        );
    }

    let voices_src =
        std::fs::read_to_string(repo_root.join("apps/rust-api/src/saved_voices.rs")).unwrap();
    for required in [
        "#[cfg(feature = \"worker\")]",
        "#[cfg(not(feature = \"worker\"))]",
        "worker_not_embedded",
    ] {
        assert!(
            voices_src.contains(required),
            "SW-7065 / LANE-6: apps/rust-api/src/saved_voices.rs missing `{required}`"
        );
    }
}

#[test]
fn sw7066_pat3_evidence_and_zero_code_edit_seams_stay_model_agnostic() {
    let repo_root = root();

    // 1. Core zero-code-edit production seams must never hardcode `pat3_demo_*` fixture IDs.
    for rel in [
        "crates/sceneworks-worker/src/generation_lane/route_resolver.rs",
        "crates/sceneworks-core/src/admission/pipeline.rs",
        "apps/web/src/optionPanels/GeneratedOptionPanel.jsx",
    ] {
        let content = std::fs::read_to_string(repo_root.join(rel))
            .unwrap_or_else(|error| panic!("failed to read {rel}: {error}"));
        assert!(
            !content.contains("pat3_demo_"),
            "SW-7066 / PAT-3 violation: {rel} must stay model-agnostic and contain zero `pat3_demo_*` literals"
        );
    }

    // 2. The PAT-3 / APP-38 evidence document must exist and explicitly record dispositions for
    //    every semi-static declaration required by APP-38 plus the 2-anchor-per-tier rule.
    let doc_rel =
        "docs/architecture/shared-generation-architecture/evidence/app-6/pat3-model-addition.md";
    let doc = std::fs::read_to_string(repo_root.join(doc_rel))
        .unwrap_or_else(|error| panic!("missing {doc_rel}: {error}"));
    for required in [
        "PAT-3",
        "APP-38",
        "ios_evidence_is_two_anchors_plus_derivation_not_a_grid",
        "lora_family.rs::SIGNATURES",
        "NATIVE_CONVERTERS",
        "CANDLE_NATIVE_CONVERTERS",
        "SAMPLER_LABELS",
        "SCHEDULER_LABELS",
        "GUIDANCE_METHOD_LABELS",
        "prompt-guides/*.md",
        "config/manifests/registry/route-policy.json",
        "MODEL_TABLE",
        "previewSupportDerivation.js",
        "jobs_store/routing/{mlx,candle}.rs",
    ] {
        assert!(
            doc.contains(required),
            "SW-7066 / APP-38 violation: {doc_rel} missing explicit disposition for `{required}`"
        );
    }
}

/// Strip line and block comments from JS/Python/Shell script sources while preserving string
/// literals verbatim so structural scanners inspect active code/paths without false positives on
/// historical prose comments.
fn tool_strip_script_comments(source: &str, ext: &str) -> String {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;
    let is_c_style = matches!(ext, "mjs" | "js" | "jsx");
    let is_hash_style = matches!(ext, "py" | "sh");
    let mut prev_non_ws: Option<u8> = None;

    while i < len {
        let b = bytes[i];
        if b == b'"' || b == b'\'' || (is_c_style && b == b'`') {
            let quote = b;
            out.push(quote as char);
            i += 1;
            while i < len {
                let ch = source[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
                if ch == '\\' && i < len {
                    let esc = source[i..].chars().next().unwrap();
                    out.push(esc);
                    i += esc.len_utf8();
                } else if ch as u32 == quote as u32 {
                    break;
                } else if is_c_style && quote != b'`' && ch == '\n' {
                    break;
                }
            }
            prev_non_ws = Some(quote);
            continue;
        }
        if is_c_style && b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if is_c_style && b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }
        if is_c_style
            && b == b'/'
            && matches!(
                prev_non_ws,
                None | Some(
                    b'(' | b'['
                        | b'{'
                        | b','
                        | b';'
                        | b':'
                        | b'='
                        | b'!'
                        | b'&'
                        | b'|'
                        | b'?'
                        | b'+'
                        | b'-'
                        | b'*'
                        | b'%'
                        | b'^'
                        | b'~'
                        | b'>'
                )
            )
        {
            // JavaScript regex literal: consume through closing `/` on the same line so quotes or
            // backticks inside regex character classes cannot desync string tracking.
            out.push('/');
            i += 1;
            let mut in_class = false;
            while i < len {
                let ch = source[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
                if ch == '\\' && i < len {
                    let esc = source[i..].chars().next().unwrap();
                    out.push(esc);
                    i += esc.len_utf8();
                } else if ch == '[' {
                    in_class = true;
                } else if ch == ']' {
                    in_class = false;
                } else if (!in_class && ch == '/') || ch == '\n' {
                    break;
                }
            }
            prev_non_ws = Some(b'/');
            continue;
        }
        if is_hash_style && b == b'#' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let ch = source[i..].chars().next().unwrap();
        out.push(ch);
        if !ch.is_whitespace() {
            prev_non_ws = if ch.is_ascii() { Some(b) } else { Some(b'a') };
        }
        i += ch.len_utf8();
    }
    out
}

fn collect_files_with_extensions(dir: &Path, extensions: &[&str], out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut sorted: Vec<_> = entries.flatten().collect();
    sorted.sort_by_key(|entry| entry.file_name());
    for entry in sorted {
        let path = entry.path();
        if path.is_dir() {
            let name = entry.file_name();
            if name == "node_modules" || name == ".git" || name == "target" {
                continue;
            }
            collect_files_with_extensions(&path, extensions, out);
        } else if let Some(ext) = path.extension().and_then(|value| value.to_str()) {
            if extensions.contains(&ext) {
                out.push(path);
            }
        }
    }
}

fn tool1_production_script_violations(rel_path: &str, source: &str) -> Vec<String> {
    let ext = Path::new(rel_path)
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("");
    let stripped = tool_strip_script_comments(source, ext);
    let forbidden = [
        (
            "generate-memory-matrix",
            "re-introduces deleted memory-matrix generator reference",
        ),
        (
            "docs/generated/memory-matrix.json",
            "re-introduces deleted generated memory-matrix JSON mirror",
        ),
        (
            "docs/generated/memory-matrix.md",
            "re-introduces deleted generated memory-matrix Markdown mirror",
        ),
        (
            "crates/sceneworks-memory-adapter/src/bin/",
            "reads or regex-parses memory-adapter binary Rust sources instead of typed dumps",
        ),
    ];
    let mut violations = Vec::new();
    for (needle, reason) in forbidden {
        if stripped.contains(needle) {
            violations.push(format!("{rel_path}: forbidden `{needle}` ({reason})"));
        }
    }
    violations
}

/// TOOL-1 / DEC-17 / DEC-6 structural guard:
/// The generated memory-matrix mirrors (`docs/generated/memory-matrix.{json,md}`), their generator
/// (`scripts/generate-memory-matrix.mjs`), the manifest declaration projector
/// (`scripts/lib/manifest-memory-declarations.mjs`), and legacy matrix artifacts stay deleted, and
/// no production script under `scripts/` may re-introduce matrix references or source-parse
/// `crates/sceneworks-memory-adapter/src/bin/*.rs`.
#[test]
fn tool1_dec17_zero_memory_matrix_artifacts_or_adapter_source_parsing() {
    // 1. Negative + positive fixture verification for the scanner helper.
    for (fixture_path, violating_source, expected_token) in [
        (
            "scripts/bad-consumer.mjs",
            r#"const m = JSON.parse(readFileSync("docs/generated/memory-matrix.json", "utf8"));"#,
            "docs/generated/memory-matrix.json",
        ),
        (
            "scripts/bad-generator.mjs",
            r#"import { buildMatrix } from "./generate-memory-matrix.mjs";"#,
            "generate-memory-matrix",
        ),
        (
            "scripts/bad-parser.mjs",
            r#"const src = readFileSync("crates/sceneworks-memory-adapter/src/bin/mlx.rs", "utf8");"#,
            "crates/sceneworks-memory-adapter/src/bin/",
        ),
        (
            "scripts/bad-parser.py",
            r#"src = Path("crates/sceneworks-memory-adapter/src/bin/candle.rs").read_text()"#,
            "crates/sceneworks-memory-adapter/src/bin/",
        ),
    ] {
        let hits = tool1_production_script_violations(fixture_path, violating_source);
        assert!(
            hits.iter().any(|hit| hit.contains(expected_token)),
            "TOOL-1 negative fixture `{fixture_path}` must fail with `{expected_token}`, got {hits:?}"
        );
    }

    let legitimate_typed_consumer = r#"
        const quotePattern = /[^"'`]/g;
        // Historical note: replaces generate-memory-matrix.mjs and docs/generated/memory-matrix.json.
        /* Legacy adapter bin reference in prose: `crates/sceneworks-memory-adapter/src/bin/mlx.rs` */
        import { loadMemoryCatalog } from "./lib/memory-catalog.mjs";
        const specs = readFileSync("config/manifests/registry/specs.json", "utf8");
        const evidence = readFileSync("config/manifests/registry/evidence.json", "utf8");
        const mlxCaps = readFileSync("config/engine-capabilities/sga/mlx.json", "utf8");
        export { loadMemoryCatalog, quotePattern, specs, evidence, mlxCaps };
    "#;
    let positive_hits =
        tool1_production_script_violations("scripts/good-consumer.mjs", legitimate_typed_consumer);
    assert!(
        positive_hits.is_empty(),
        "TOOL-1 positive typed-dump consumer fixture must be accepted, got {positive_hits:?}"
    );

    // 2. Live repository assertions: retired artifacts must remain absent.
    let repo_root = root();
    for retired in [
        "scripts/generate-memory-matrix.mjs",
        "docs/generated/memory-matrix.json",
        "docs/generated/memory-matrix.md",
        "scripts/lib/manifest-memory-declarations.mjs",
        "crates/sceneworks-core/src/jobs_store/routing/matrix.rs",
        "config/backend-capabilities/matrix.json",
    ] {
        assert!(
            !repo_root.join(retired).exists(),
            "TOOL-1 / DEC-17 violation: retired memory-matrix artifact re-appeared at `{retired}`"
        );
    }

    // 3. Scan all production scripts under `scripts/` (excluding test suites).
    let mut scripts = Vec::new();
    collect_files_with_extensions(
        &repo_root.join("scripts"),
        &["mjs", "py", "sh"],
        &mut scripts,
    );
    let mut violations = Vec::new();
    for path in scripts {
        let rel = path
            .strip_prefix(&repo_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let file_name = path
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("");
        if file_name.ends_with(".test.mjs")
            || file_name.ends_with("_test.py")
            || file_name.starts_with("test_")
        {
            continue;
        }
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("failed to read {rel}: {error}"));
        violations.extend(tool1_production_script_violations(&rel, &source));
    }
    assert!(
        violations.is_empty(),
        "TOOL-1 / DEC-17 violation in production scripts/:\n{violations:#?}"
    );
}

/// Explicit, documented backend-runtime exceptions allowed under
/// `crates/sceneworks-memory-adapter/src/`.
///
/// Boundary (TOOL-2 / SW-7069):
/// - `crates/sceneworks-memory-adapter/src/` owns the generic registered-route runner and shared
///   protocol library (`lib.rs`, `adapter_common.rs`, `generic_runner.rs`, `native_boundary.rs`,
///   `protocol_fields.rs`, `registered_route.rs`).
/// - `crates/sceneworks-memory-adapter/src/bin/` owns ONLY the two backend entrypoints (`mlx.rs`,
///   `candle.rs`), their backend-level runtime hook wrappers (`mlx_runtime_family.rs`,
///   `candle_runtime_family.rs`), and shared test harnesses (`mlx_registered_route_tests.rs`,
///   `candle_registered_route_tests.rs`, `mlx_exceeded_bound_tests.rs`, `adapter_test_support.rs`).
/// - No per-model-family module file (e.g., `mlx_flux3.rs`, `candle_sdxl.rs`) and no
///   `match provider` / `match target.provider` per-family dispatch arm may exist in this crate.
const TOOL2_ALLOWED_ADAPTER_MODULES: &[&str] = &[
    "crates/sceneworks-memory-adapter/src/adapter_common.rs",
    "crates/sceneworks-memory-adapter/src/generic_runner.rs",
    "crates/sceneworks-memory-adapter/src/lib.rs",
    "crates/sceneworks-memory-adapter/src/native_boundary.rs",
    "crates/sceneworks-memory-adapter/src/protocol_fields.rs",
    "crates/sceneworks-memory-adapter/src/registered_route.rs",
    "crates/sceneworks-memory-adapter/src/bin/adapter_test_support.rs",
    "crates/sceneworks-memory-adapter/src/bin/candle.rs",
    "crates/sceneworks-memory-adapter/src/bin/candle_registered_route_tests.rs",
    "crates/sceneworks-memory-adapter/src/bin/candle_runtime_family.rs",
    "crates/sceneworks-memory-adapter/src/bin/mlx.rs",
    "crates/sceneworks-memory-adapter/src/bin/mlx_exceeded_bound_tests.rs",
    "crates/sceneworks-memory-adapter/src/bin/mlx_registered_route_tests.rs",
    "crates/sceneworks-memory-adapter/src/bin/mlx_runtime_family.rs",
];

fn tool2_disallowed_adapter_module_paths(rel_paths: &[String]) -> Vec<String> {
    let allowed: BTreeSet<&str> = TOOL2_ALLOWED_ADAPTER_MODULES.iter().copied().collect();
    rel_paths
        .iter()
        .filter(|rel| !allowed.contains(rel.as_str()))
        .map(|rel| {
            format!(
                "{rel}: disallowed per-family or undocumented module in sceneworks-memory-adapter \
                 (only generic runner + documented backend-runtime exceptions are permitted)"
            )
        })
        .collect()
}

fn tool2_expr_targets_provider_dispatch(expr: &Expr) -> bool {
    match expr {
        Expr::Reference(reference) => tool2_expr_targets_provider_dispatch(&reference.expr),
        Expr::Paren(paren) => tool2_expr_targets_provider_dispatch(&paren.expr),
        Expr::Group(group) => tool2_expr_targets_provider_dispatch(&group.expr),
        Expr::Tuple(tuple) => tuple.elems.iter().any(tool2_expr_targets_provider_dispatch),
        Expr::MethodCall(call) => {
            let method = call.method.to_string();
            if matches!(
                method.as_str(),
                "provider" | "provider_id" | "model_id" | "family"
            ) {
                true
            } else if matches!(
                method.as_str(),
                "as_str" | "as_ref" | "as_deref" | "to_string" | "trim"
            ) {
                tool2_expr_targets_provider_dispatch(&call.receiver)
            } else {
                false
            }
        }
        Expr::Path(path) => path
            .path
            .segments
            .last()
            .map(|seg| {
                matches!(
                    seg.ident.to_string().as_str(),
                    "provider" | "provider_id" | "model_id" | "family"
                )
            })
            .unwrap_or(false),
        Expr::Field(field) => match &field.member {
            syn::Member::Named(name) => matches!(
                name.to_string().as_str(),
                "provider" | "provider_id" | "model_id" | "family"
            ),
            syn::Member::Unnamed(_) => false,
        },
        _ => false,
    }
}

fn tool2_provider_dispatch_violations(rel_path: &str, source: &str) -> Vec<String> {
    struct ProviderMatchFinder<'a> {
        rel_path: &'a str,
        violations: Vec<String>,
    }
    impl<'ast> Visit<'ast> for ProviderMatchFinder<'_> {
        fn visit_expr_match(&mut self, node: &'ast syn::ExprMatch) {
            if tool2_expr_targets_provider_dispatch(&node.expr) {
                let scrutinee = node.expr.to_token_stream().to_string();
                self.violations.push(format!(
                    "{}: forbidden per-family dispatch `match {scrutinee}` in sceneworks-memory-adapter",
                    self.rel_path
                ));
            }
            visit::visit_expr_match(self, node);
        }
    }
    let ast = parse(source);
    let mut finder = ProviderMatchFinder {
        rel_path,
        violations: Vec::new(),
    };
    finder.visit_file(&ast);
    finder.violations
}

/// TOOL-2 / DEC-6 structural guard:
/// `crates/sceneworks-memory-adapter/src/` stays generic over registered routes — zero per-family
/// module files outside the documented backend-runtime exceptions and zero `match provider` /
/// `match target.provider` dispatch arms.
#[test]
fn tool2_memory_adapter_has_zero_per_family_modules_or_dispatch_arms() {
    // 1. Negative + positive fixture verification for module allowlist.
    let bad_modules = tool2_disallowed_adapter_module_paths(&[
        "crates/sceneworks-memory-adapter/src/bin/mlx.rs".to_owned(),
        "crates/sceneworks-memory-adapter/src/bin/mlx_flux3.rs".to_owned(),
    ]);
    assert!(
        bad_modules.iter().any(|msg| msg.contains("mlx_flux3.rs")),
        "TOOL-2 negative module fixture `mlx_flux3.rs` must be rejected, got {bad_modules:?}"
    );
    let good_modules = tool2_disallowed_adapter_module_paths(&[
        "crates/sceneworks-memory-adapter/src/bin/mlx.rs".to_owned(),
        "crates/sceneworks-memory-adapter/src/bin/mlx_runtime_family.rs".to_owned(),
        "crates/sceneworks-memory-adapter/src/bin/candle_runtime_family.rs".to_owned(),
    ]);
    assert!(
        good_modules.is_empty(),
        "TOOL-2 documented backend-runtime exception modules must be accepted, got {good_modules:?}"
    );

    // 2. Negative + positive fixture verification for AST dispatch check.
    for (fixture_name, violating_source) in [
        (
            "direct_provider_match",
            r#"fn run(provider: &str) { match provider { "flux_dev" => (), _ => () } }"#,
        ),
        (
            "target_provider_match",
            r#"fn run(target: Target) { match target.provider.as_str() { "flux_dev" => (), _ => () } }"#,
        ),
        (
            "method_family_match",
            r#"fn run(dispatch: Dispatch) { match dispatch.family() { Some("flux") => (), _ => () } }"#,
        ),
        (
            "tuple_provider_match",
            r#"fn run(target: Target, modality: Modality) { match (target.provider.as_str(), modality) { ("flux_dev", _) => (), _ => () } }"#,
        ),
    ] {
        let hits = tool2_provider_dispatch_violations(fixture_name, violating_source);
        assert!(
            !hits.is_empty(),
            "TOOL-2 negative dispatch fixture `{fixture_name}` must be rejected"
        );
    }
    let legitimate_backend_hook = r#"
        // Comments mentioning `match provider { "flux_dev" => () }` are ignored by AST parsing.
        fn run_backend_hook(modality: Modality, load_shape: &str) {
            match modality {
                Modality::Image => match load_shape {
                    "plain" => (),
                    _ => (),
                },
                Modality::Video => (),
            }
        }
    "#;
    let hook_hits =
        tool2_provider_dispatch_violations("good_backend_hook.rs", legitimate_backend_hook);
    assert!(
        hook_hits.is_empty(),
        "TOOL-2 legitimate backend-hook fixture must be accepted, got {hook_hits:?}"
    );

    // 3. Live repository assertions across `crates/sceneworks-memory-adapter/src/`.
    let repo_root = root();
    let adapter_files = rust_sources(&repo_root.join("crates/sceneworks-memory-adapter/src"));
    let rel_paths: Vec<String> = adapter_files
        .iter()
        .map(|path| {
            path.strip_prefix(&repo_root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect();
    let module_violations = tool2_disallowed_adapter_module_paths(&rel_paths);
    assert!(
        module_violations.is_empty(),
        "TOOL-2 violation: unexpected module(s) in crates/sceneworks-memory-adapter/src/:\n{module_violations:#?}"
    );

    let mut dispatch_violations = Vec::new();
    for (path, rel) in adapter_files.iter().zip(rel_paths.iter()) {
        let source = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("failed to read {rel}: {error}"));
        dispatch_violations.extend(tool2_provider_dispatch_violations(rel, &source));
    }
    assert!(
        dispatch_violations.is_empty(),
        "TOOL-2 violation: per-family provider dispatch found in sceneworks-memory-adapter:\n{dispatch_violations:#?}"
    );
}

const TOOL3_RETIRED_WEB_MIRRORS: &[&str] = &[
    "apps/web/src/modelCatalog.js",
    "apps/web/src/tierSuggestion.js",
    "apps/web/src/registryTierEvidence.js",
];

fn tool3_present_web_hand_mirrors(base: &Path) -> Vec<&'static str> {
    TOOL3_RETIRED_WEB_MIRRORS
        .iter()
        .copied()
        .filter(|rel| base.join(rel).exists())
        .collect()
}

fn tool3_web_mirror_import_violations(rel_path: &str, source: &str) -> Vec<String> {
    let ext = Path::new(rel_path)
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("js");
    let stripped = tool_strip_script_comments(source, ext);
    let mut violations = Vec::new();
    for forbidden in [
        "modelCatalog.js",
        "tierSuggestion.js",
        "registryTierEvidence.js",
        "/modelCatalog\"",
        "/modelCatalog'",
        "/tierSuggestion\"",
        "/tierSuggestion'",
        "/registryTierEvidence\"",
        "/registryTierEvidence'",
        "docs/generated/memory-matrix.json",
    ] {
        if stripped.contains(forbidden) {
            violations.push(format!(
                "{rel_path}: forbidden reference to retired web hand-mirror `{forbidden}`"
            ));
        }
    }
    violations
}

/// TOOL-3 / DEC-6 structural guard:
/// Retired web hand-mirrors (`modelCatalog.js`, `tierSuggestion.js`, `registryTierEvidence.js`)
/// stay deleted; web UI reads served model metadata and `model.memoryGuidance` from `/api/v1/models`.
#[test]
fn tool3_zero_web_catalog_or_tier_suggestion_hand_mirrors() {
    // 1. Negative + positive fixture verification (filesystem + source import guard).
    let unique = format!(
        "sceneworks-tool3-guard-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let temp_root = std::env::temp_dir().join(unique);
    let temp_web_src = temp_root.join("apps/web/src");
    std::fs::create_dir_all(&temp_web_src).unwrap();

    // Positive filesystem fixture: only legitimate `quantTier.js` exists.
    std::fs::write(
        temp_web_src.join("quantTier.js"),
        "export function suggestTier() {}\n",
    )
    .unwrap();
    assert!(
        tool3_present_web_hand_mirrors(&temp_root).is_empty(),
        "TOOL-3 positive filesystem fixture with only quantTier.js must pass"
    );

    // Negative filesystem fixture: re-introducing `tierSuggestion.js` must be caught.
    std::fs::write(
        temp_web_src.join("tierSuggestion.js"),
        "export const MIRROR = {};\n",
    )
    .unwrap();
    let present = tool3_present_web_hand_mirrors(&temp_root);
    let _ = std::fs::remove_dir_all(&temp_root);
    assert_eq!(
        present,
        vec!["apps/web/src/tierSuggestion.js"],
        "TOOL-3 negative filesystem fixture must reject retired tierSuggestion.js"
    );

    // Negative + positive import fixtures.
    let bad_import = tool3_web_mirror_import_violations(
        "apps/web/src/BadCaller.jsx",
        r#"import { suggestTier } from "./tierSuggestion.js";"#,
    );
    assert!(
        bad_import
            .iter()
            .any(|hit| hit.contains("tierSuggestion.js")),
        "TOOL-3 negative import fixture must reject tierSuggestion.js import, got {bad_import:?}"
    );
    let bad_extensionless_import = tool3_web_mirror_import_violations(
        "apps/web/src/BadExtensionlessCaller.jsx",
        r#"import { suggestTier } from "./tierSuggestion";"#,
    );
    assert!(
        bad_extensionless_import
            .iter()
            .any(|hit| hit.contains("/tierSuggestion\"")),
        "TOOL-3 negative extensionless import fixture must reject ./tierSuggestion import, got {bad_extensionless_import:?}"
    );
    let good_import = tool3_web_mirror_import_violations(
        "apps/web/src/GoodCaller.jsx",
        r#"
            // Replaced legacy tierSuggestion.js with served model.memoryGuidance.
            import { suggestTier, memoryLane } from "./quantTier.js";
            import { getStatus } from "./modelCatalogStatus";
            export { suggestTier, memoryLane, getStatus };
        "#,
    );
    assert!(
        good_import.is_empty(),
        "TOOL-3 positive import fixture must be accepted, got {good_import:?}"
    );
    let good_jsx_comment = tool3_web_mirror_import_violations(
        "apps/web/src/GoodJsxCaller.jsx",
        r#"export function Card() { return <div>ok</div> // replaced tierSuggestion.js
        }"#,
    );
    assert!(
        good_jsx_comment.is_empty(),
        "TOOL-3 positive JSX fixture with trailing comment after closing tag must be accepted, got {good_jsx_comment:?}"
    );

    // 2. Live repository assertions.
    let repo_root = root();
    let live_mirrors = tool3_present_web_hand_mirrors(&repo_root);
    assert!(
        live_mirrors.is_empty(),
        "TOOL-3 violation: retired web hand-mirror file(s) re-appeared: {live_mirrors:?}"
    );

    let mut web_sources = Vec::new();
    collect_files_with_extensions(
        &repo_root.join("apps/web/src"),
        &["js", "jsx"],
        &mut web_sources,
    );
    let mut import_violations = Vec::new();
    for path in web_sources {
        let rel = path
            .strip_prefix(&repo_root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let file_name = path
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("");
        if file_name.ends_with(".test.js") || file_name.ends_with(".test.jsx") {
            continue;
        }
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("failed to read {rel}: {error}"));
        import_violations.extend(tool3_web_mirror_import_violations(&rel, &source));
    }
    assert!(
        import_violations.is_empty(),
        "TOOL-3 violation: production web sources reference retired hand-mirrors:\n{import_violations:#?}"
    );
}
