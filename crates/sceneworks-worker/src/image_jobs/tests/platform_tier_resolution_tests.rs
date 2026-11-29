//! SW-7285 S1: a packed q4/q8 tier the catalog platform-splits onto a Candle-native twin resolves
//! from the twin row this OS installs, at every image resolution entry point; families without a
//! twin resolve exactly as before.
//!
//! The fixtures are the SHIPPED catalog entries with the twin added the way a family's twin story
//! adds it (the MLX q4/q8 rows narrowed to `["macos"]`, a `-candle` twin row for
//! `["windows","linux"]` with the same variant/files/default), so the tests exercise the real rows
//! rather than a guessed shape. This module runs on the Candle lane (Windows/Linux); the macOS
//! answer for the same fixture is pinned through the OS-explicit `TierRoots::for_entry`.

use super::super::ImageRequest;
use super::qwen_image_2_1_tier_dir;
use super::resolve_weights_dir;
use crate::platform_tier_roots::TierRoots;
use crate::Path;
use crate::PathBuf;
use crate::Value;
use serde_json::json;

const CANDLE_REVISION: &str = "c0ffee0000000000000000000000000000000001";

fn shipped_entry(model_id: &str) -> Value {
    let manifest =
        sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
    manifest["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == model_id)
        .unwrap_or_else(|| panic!("{model_id} is builtin"))
        .clone()
}

/// `entry` in its pre-twin shape: any shipped `candle_repo` rows dropped and the `mlx_repo` packed
/// rows visible on every OS — the regression fixture for a family without a twin.
fn untwinned(mut entry: Value, mlx_repo: &str, candle_repo: &str) -> Value {
    let downloads = entry["downloads"].as_array_mut().unwrap();
    downloads.retain(|row| row["repo"] != candle_repo);
    for row in downloads.iter_mut() {
        if row["repo"] == mlx_repo && matches!(row["variant"].as_str(), Some("q4" | "q8")) {
            row["platforms"] = json!(["macos", "windows", "linux"]);
        }
    }
    entry
}

/// `entry` with its `mlx_repo` q4/q8 rows twinned onto `candle_repo` at [`CANDLE_REVISION`]
/// (SW-7285 manifest shape); a shipped twin is replaced so the fixture pin is the only one.
fn twinned(entry: Value, mlx_repo: &str, candle_repo: &str) -> Value {
    let mut entry = untwinned(entry, mlx_repo, candle_repo);
    let downloads = entry["downloads"].as_array_mut().unwrap();
    let mut twins = Vec::new();
    for row in downloads.iter_mut() {
        let packed = matches!(row["variant"].as_str(), Some("q4" | "q8"));
        if packed && row["repo"] == mlx_repo {
            row["platforms"] = json!(["macos"]);
            let mut twin = row.clone();
            twin["repo"] = json!(candle_repo);
            twin["revision"] = json!(CANDLE_REVISION);
            twin["platforms"] = json!(["windows", "linux"]);
            twins.push(twin);
        }
    }
    assert!(!twins.is_empty(), "{mlx_repo} has packed rows to twin");
    downloads.extend(twins);
    entry
}

fn revision_of(entry: &Value, repo: &str, tier: &str) -> String {
    entry["downloads"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["repo"] == repo && row["variant"] == tier)
        .and_then(|row| row["revision"].as_str())
        .unwrap_or_else(|| panic!("{repo} {tier} row"))
        .to_owned()
}

struct Hub {
    _root: tempfile::TempDir,
    _guard: sceneworks_core::hf_home::test_support::CacheRootGuard,
    data: PathBuf,
    hub: PathBuf,
}

impl Hub {
    /// A private hub cache under a temp dir, so no fixture write can reach the real shared cache.
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let data = root.path().join("data");
        let hub = root.path().join("private-hub");
        let guard =
            sceneworks_core::hf_home::test_support::CacheRootGuard::new(data.clone(), hub.clone());
        assert_eq!(crate::huggingface_hub_cache_dir(&data), hub);
        Self {
            _root: root,
            _guard: guard,
            data,
            hub,
        }
    }

    fn snapshot(&self, repo: &str, revision: &str) -> PathBuf {
        self.hub
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots")
            .join(revision)
    }

    /// Stage `<repo>@<revision>/<tier>/<file>` (a minimal loadable tier for the probe in use).
    fn stage(&self, repo: &str, revision: &str, tier: &str, file: &str) -> PathBuf {
        let path = self.snapshot(repo, revision).join(tier).join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"weights").unwrap();
        self.snapshot(repo, revision).join(tier)
    }

    fn settings(&self) -> crate::Settings {
        let mut settings = crate::test_env::offline_settings();
        settings.data_dir = self.data.clone();
        settings.backend_candle_enabled = true;
        settings
    }
}

fn request(model: &str, bits: Option<i64>, entry: &Value) -> ImageRequest {
    let mut advanced = serde_json::Map::new();
    if let Some(bits) = bits {
        advanced.insert("mlxQuantize".to_owned(), json!(bits));
    }
    let payload = json!({
        "model": model,
        "prompt": "a lighthouse",
        "advanced": advanced,
        "modelManifestEntry": entry,
    });
    let payload = payload.as_object().unwrap();
    ImageRequest::from_resolved(payload, payload).unwrap()
}

fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn assert_resolves(request: &ImageRequest, settings: &crate::Settings, expected: &Path) {
    let resolved = resolve_weights_dir(request, settings)
        .unwrap()
        .unwrap_or_else(|| panic!("{} resolves", request.model));
    assert_eq!(
        canonical(&resolved),
        canonical(expected),
        "{}",
        request.model
    );
}

/// A plain `MODEL_TABLE` standard-tier family (`qwen_image`): q4/q8 off the Candle twin, bf16 off
/// the MLX re-host, and — the regression half — the shipped untwinned entry keeps every tier on the
/// MLX re-host even when a stray twin snapshot is in the cache.
#[test]
fn standard_tier_family_reads_packed_tiers_from_the_os_twin_and_bf16_from_mlx() {
    const MLX: &str = "SceneWorks/qwen-image-mlx";
    const CANDLE: &str = "SceneWorks/qwen-image-candle";
    let hub = Hub::new();
    let settings = hub.settings();
    let shipped = untwinned(shipped_entry("qwen_image"), MLX, CANDLE);
    let mlx_revision = revision_of(&shipped, MLX, "q4");
    let weights = "transformer/diffusion_pytorch_model.safetensors";
    let mlx = ["q4", "q8", "bf16"].map(|tier| hub.stage(MLX, &mlx_revision, tier, weights));
    let candle = ["q4", "q8"].map(|tier| hub.stage(CANDLE, CANDLE_REVISION, tier, weights));
    let twin = twinned(shipped.clone(), MLX, CANDLE);

    assert_resolves(
        &request("qwen_image", Some(4), &twin),
        &settings,
        &candle[0],
    );
    assert_resolves(
        &request("qwen_image", Some(8), &twin),
        &settings,
        &candle[1],
    );
    assert_resolves(&request("qwen_image", Some(0), &twin), &settings, &mlx[2]);

    // Untwinned (the pre-SW-7285 shape every untwinned family still has): exactly as before.
    assert_resolves(
        &request("qwen_image", Some(4), &shipped),
        &settings,
        &mlx[0],
    );
    assert_resolves(
        &request("qwen_image", Some(8), &shipped),
        &settings,
        &mlx[1],
    );
    assert_resolves(
        &request("qwen_image", Some(0), &shipped),
        &settings,
        &mlx[2],
    );

    // macOS keeps the MLX re-host for the same twinned fixture.
    let roots = TierRoots::for_entry(&hub.data, &twin, "macos", MLX, Some(PathBuf::from("mlx")));
    assert_eq!(roots, TierRoots::single(PathBuf::from("mlx")));

    // The SHIPPED entry declares the published twin: its q4 resolves off the twin's own pin.
    let published = shipped_entry("qwen_image");
    let published_revision = revision_of(&published, CANDLE, "q4");
    assert_eq!(
        published_revision,
        "574b223f0461219e347f399aa62cf9eec430fbfb"
    );
    let published_q4 = hub.stage(CANDLE, &published_revision, "q4", weights);
    assert_resolves(
        &request("qwen_image", Some(4), &published),
        &settings,
        &published_q4,
    );
}

/// With ONLY the Candle twin installed (a fresh Windows install never fetches the MLX q4/q8), the
/// packed tier still resolves; and with the twin declared but absent, the MLX re-host's packed
/// tier is never read in its place.
#[test]
fn a_twin_only_install_resolves_and_a_missing_twin_is_never_replaced_by_mlx_blocks() {
    const MLX: &str = "SceneWorks/qwen-image-mlx";
    const CANDLE: &str = "SceneWorks/qwen-image-candle";
    let weights = "transformer/diffusion_pytorch_model.safetensors";
    let twin = twinned(shipped_entry("qwen_image"), MLX, CANDLE);

    let only_twin = Hub::new();
    let q4 = only_twin.stage(CANDLE, CANDLE_REVISION, "q4", weights);
    assert_resolves(
        &request("qwen_image", Some(4), &twin),
        &only_twin.settings(),
        &q4,
    );

    let only_mlx = Hub::new();
    let mlx_revision = revision_of(&twin, MLX, "q4");
    only_mlx.stage(MLX, &mlx_revision, "q4", weights);
    let bf16 = only_mlx.stage(MLX, &mlx_revision, "bf16", weights);
    // q4 is declared off the twin, which is absent: the chain lands on the installed bf16, never on
    // the MLX-affine q4 the Candle lane would have to repack.
    assert_resolves(
        &request("qwen_image", Some(4), &twin),
        &only_mlx.settings(),
        &bf16,
    );
}

/// The Krea 2 Turbo turnkey picker (`krea_model_subdir`) reads its packed tiers off the twin.
#[test]
fn krea_turnkey_reads_packed_tiers_from_the_os_twin() {
    const MLX: &str = "SceneWorks/krea-2-turbo-mlx";
    const CANDLE: &str = "SceneWorks/krea-2-turbo-candle";
    let hub = Hub::new();
    let settings = hub.settings();
    let shipped = untwinned(shipped_entry("krea_2_turbo"), MLX, CANDLE);
    let mlx_revision = revision_of(&shipped, MLX, "q8");
    let weights = "transformer/diffusion_pytorch_model.safetensors";
    let mlx_q8 = hub.stage(MLX, &mlx_revision, "q8", weights);
    let candle_q8 = hub.stage(CANDLE, CANDLE_REVISION, "q8", weights);
    let candle_q4 = hub.stage(CANDLE, CANDLE_REVISION, "q4", weights);
    let twin = twinned(shipped.clone(), MLX, CANDLE);
    assert_resolves(
        &request("krea_2_turbo", Some(8), &twin),
        &settings,
        &candle_q8,
    );
    assert_resolves(
        &request("krea_2_turbo", Some(4), &twin),
        &settings,
        &candle_q4,
    );
    assert_resolves(
        &request("krea_2_turbo", Some(8), &shipped),
        &settings,
        &mlx_q8,
    );
}

/// The certified-artifact path (`flux2_dev`): a twin-resolved q4 is certified against the twin
/// row's repo + revision, and an MLX-rehost dir is not; untwinned, the MLX pin certifies as before.
#[test]
fn certified_artifact_path_binds_the_os_twin_row() {
    const MLX: &str = "SceneWorks/flux2-dev-mlx";
    const CANDLE: &str = "SceneWorks/flux2-dev-candle";
    let hub = Hub::new();
    let settings = hub.settings();
    let shipped = untwinned(shipped_entry("flux2_dev"), MLX, CANDLE);
    let mlx_revision = revision_of(&shipped, MLX, "q4");
    let weights = "transformer/diffusion_pytorch_model.safetensors";
    let mlx_q4 = hub.stage(MLX, &mlx_revision, "q4", weights);
    let candle_q4 = hub.stage(CANDLE, CANDLE_REVISION, "q4", weights);
    let twin = twinned(shipped.clone(), MLX, CANDLE);
    let certified = |dir: &Path, entry: &Value| {
        super::super::load_spec::candle_certified_artifact_path(
            "flux2_dev",
            &settings,
            dir,
            "q4",
            entry.as_object().unwrap(),
        )
    };
    assert!(certified(&candle_q4, &twin));
    assert!(!certified(&mlx_q4, &twin));
    assert!(certified(&mlx_q4, &shipped));
    assert!(!certified(&candle_q4, &shipped));
}

/// The split-repo Qwen-Image 2.1 resolver reads each tier off the row THIS OS installs.
#[test]
fn qwen_image_2_1_split_tiers_read_the_os_twin_row() {
    const MLX: &str = "SceneWorks/qwen-image-2-1-mlx";
    const CANDLE: &str = "SceneWorks/qwen-image-2-1-candle";
    let hub = Hub::new();
    let settings = hub.settings();
    let shipped = untwinned(shipped_entry("qwen_image_2_1"), MLX, CANDLE);
    let mlx_revision = revision_of(&shipped, MLX, "q4");
    let stage_packed = |repo: &str, revision: &str, tier: &str| {
        let dir = hub.stage(repo, revision, tier, "transformer/model.safetensors");
        std::fs::write(
            dir.join("transformer/config.json"),
            br#"{"quantization":{"bits":4}}"#,
        )
        .unwrap();
        dir
    };
    let mlx_q4 = stage_packed(MLX, &mlx_revision, "q4");
    let candle_q4 = stage_packed(CANDLE, CANDLE_REVISION, "q4");
    let twin = twinned(shipped.clone(), MLX, CANDLE);
    let resolve = |entry: &Value| {
        qwen_image_2_1_tier_dir(&settings, &request("qwen_image_2_1", Some(4), entry))
            .unwrap()
            .map(|(dir, tier)| (canonical(&dir), tier))
    };
    assert_eq!(resolve(&twin), Some((canonical(&candle_q4), "q4")));
    assert_eq!(resolve(&shipped), Some((canonical(&mlx_q4), "q4")));
}
