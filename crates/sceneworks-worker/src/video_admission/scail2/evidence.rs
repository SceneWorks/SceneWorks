//! Compact projection of a completed physical capture. The approved index hash binds
//! the raw receipt, native axes and each independently reviewed upper bound together.
use gen_core::generator::scail2_fit::{Scail2FitAxes, Scail2FitBackend, Scail2FitWitness};
use serde::Deserialize;
use std::sync::OnceLock;

const INDEX: &[u8] = include_bytes!("../../../../../config/scail2-plural-memory.json");
const APPROVED_INDEX_SHA256: &str =
    "2321faa988cf91dadd6e7273b8d6511db1c9f86c310896831943ba938b28ac2a";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Capture {
    platform: String,
    inference_revision: String,
    device: String,
    runtime: String,
    artifact_id: u64,
    receipt_sha256: String,
    guard_policy_sha256: String,
    accepted: bool,
    count_accepted: Option<bool>,
    recovery_certificate_sha256: Option<String>,
    post_execution_verified: bool,
    guard_exit_code: i32,
    axes: Scail2FitAxes,
    prompt_tokens: Vec<u32>,
    bounds: PhysicalBounds,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, tag = "measurement", rename_all = "snake_case")]
enum PhysicalBounds {
    DarwinLifetimeFootprint {
        unified: Envelope,
        mlx_decode_budget_bytes: u64,
    },
    WindowsJobAndWddm {
        // Provenance only: the physical card that ran the capture. Hosts match the hardware
        // class (device model, total device memory, driver) and native execution axes, so an
        // identical second card, or the same card after a reboot renumbers its LUID, qualifies.
        capture_adapter: CaptureAdapter,
        /// `nvidia-smi memory.total` (MiB) of the capture card.
        device_total_mib: u64,
        device_interval: Option<DeviceInterval>,
        host: Envelope,
        device: Envelope,
    },
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum DeviceInterval {
    LoadThroughCompletedRgb,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaptureAdapter {
    cuda_uuid: String,
    luid: String,
    node_mask: u32,
}

impl CaptureAdapter {
    fn valid(&self) -> bool {
        let Some(uuid) = self.cuda_uuid.strip_prefix("GPU-") else {
            return false;
        };
        let Some((high, low)) = self
            .luid
            .strip_prefix("luid_0x")
            .and_then(|v| v.split_once("_0x"))
        else {
            return false;
        };
        uuid::Uuid::try_parse(uuid).is_ok_and(|id| id.hyphenated().to_string() == uuid)
            && valid_hex(high, 8)
            && valid_hex(low, 8)
            && (high != "00000000" || low != "00000000")
            && self.node_mask.is_power_of_two()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, tag = "basis", rename_all = "snake_case")]
enum Envelope {
    GuardedCeiling {
        observed_peak_bytes: u64,
        guard_ceiling_bytes: u64,
        unsampled_overshoot_upper_bytes: u64,
    },
    /// A completed aggregate on this exact hardware, native policy and topology.
    /// The archived review explains which allocations coexist and the allowance for
    /// repeatability or sampling. The worker's live reserve is applied separately.
    MeasuredAggregate {
        observed_peak_bytes: u64,
        classified_peak_bytes: u64,
        co_live_extra_bytes: u64,
        uncertainty_allowance_bytes: u64,
        review_sha256: String,
    },
}

impl Envelope {
    fn price(&self, floor: u64) -> Result<u64, String> {
        let upper = match self {
            Self::GuardedCeiling {
                observed_peak_bytes,
                guard_ceiling_bytes,
                unsampled_overshoot_upper_bytes,
            } if *observed_peak_bytes > 0 && observed_peak_bytes <= guard_ceiling_bytes => {
                guard_ceiling_bytes.checked_add(*unsampled_overshoot_upper_bytes)
            }
            Self::MeasuredAggregate {
                observed_peak_bytes,
                classified_peak_bytes,
                co_live_extra_bytes,
                uncertainty_allowance_bytes,
                review_sha256,
            } if *observed_peak_bytes > 0
                && classified_peak_bytes >= observed_peak_bytes
                && valid_hex(review_sha256, 64) =>
            {
                classified_peak_bytes
                    .checked_add(*co_live_extra_bytes)
                    .and_then(|covered| covered.checked_add(*uncertainty_allowance_bytes))
            }
            _ => return Err("capture has no reviewed physical bound or measured aggregate".into()),
        };
        upper
            .filter(|upper| *upper >= floor)
            .ok_or_else(|| "physical price cannot cover its native floor".into())
    }
}

/// The oldest macOS product version SceneWorks supports. It is the only OS condition on a
/// Mac: a capture's exact OS build (`runtime`) is provenance and never selects a host.
pub(super) const MACOS_MINIMUM_PRODUCT_VERSION: &str = "26.2";

/// Numeric components of a macOS product version (`kern.osproductversion`, e.g. `27.0.1`).
fn macos_product_version(text: &str) -> Option<[u32; 3]> {
    let parts: Vec<_> = text.trim().split('.').collect();
    if !(1..=3).contains(&parts.len()) {
        return None;
    }
    let mut version = [0; 3];
    for (slot, part) in version.iter_mut().zip(parts) {
        if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        *slot = part.parse().ok()?;
    }
    Some(version)
}

/// Whether a Mac's product version is at or above [`MACOS_MINIMUM_PRODUCT_VERSION`].
pub(super) fn meets_macos_minimum(product_version: &str) -> bool {
    macos_product_version(product_version)
        .zip(macos_product_version(MACOS_MINIMUM_PRODUCT_VERSION))
        .is_some_and(|(version, minimum)| version >= minimum)
}

#[cfg(test)]
#[test]
fn macos_minimum_compares_product_versions_numerically() {
    for supported in ["26.2", "26.2.1", "26.10", "27", "27.0.1", "30.0"] {
        assert!(meets_macos_minimum(supported), "{supported}");
    }
    for refused in [
        "26.1", "26.1.9", "25.10", "26", "", "26B131", "26.2.x", "26..2", "26.2.1.1",
    ] {
        assert!(!meets_macos_minimum(refused), "{refused}");
    }
}

/// The hardware class a capture was measured on. Two physical cards of one class run the
/// same native allocations, so a measurement on either prices both.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct HostClass {
    pub(super) device: String,
    pub(super) runtime: String,
    /// Total accelerator memory in MiB for a discrete CUDA device; `None` for unified memory.
    pub(super) device_total_mib: Option<u64>,
}

impl HostClass {
    pub(super) fn new(device: &str, runtime: &str, device_total_mib: Option<u64>) -> Option<Self> {
        let (device, runtime) = (device.trim(), runtime.trim());
        (!device.is_empty()
            && !runtime.is_empty()
            && !runtime.contains(['\n', ','])
            && device_total_mib != Some(0))
        .then(|| Self {
            device: device.to_owned(),
            runtime: runtime.to_owned(),
            device_total_mib,
        })
    }
}

pub(super) struct QualifiedWitness {
    platform: String,
    pub(super) inference_revision: String,
    pub(super) class: HostClass,
    pub(super) artifact_id: u64,
    pub(super) evidence_sha256: String,
    pub(super) witness: Scail2FitWitness,
}

impl QualifiedWitness {
    pub(super) fn covers(&self, platform: &str, count: usize) -> bool {
        // Capture revision is provenance, not an admission key. A pin change must
        // preserve the same physical bounds; receipt and native-axis checks still apply.
        self.platform == platform && (2..=self.witness.axes.references as usize).contains(&count)
    }

    /// The capture's physical card identity is provenance and never selects a host. On a Mac
    /// the host's `runtime` is its product version: the chip selects the evidence, and the
    /// only OS condition is the supported minimum, whatever build the capture ran on.
    pub(super) fn matches_host(&self, host: &HostClass) -> bool {
        if self.platform == "macos" {
            return self.class.device == host.device
                && host.device_total_mib.is_none()
                && meets_macos_minimum(&host.runtime);
        }
        self.class == *host
    }
}

fn valid_hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl Capture {
    fn source_accepted(&self) -> bool {
        const ARCHIVED_SIX_ARTIFACT: u64 = 14_719_969_057;
        const ARCHIVED_SIX_RECEIPT: &str =
            "750313a3cdb89dd4a0e4e49b31935949301b309fe9410f2bf0ce47cb4628575f";
        const RECOVERY_CERTIFICATE: &str =
            "dcc7c1eb186b001c75f4a9df2d49dd06501e8064be7d1818adb2ea59031c093f";
        const FOUR_COUNT_ARTIFACT: u64 = 14_725_116_132;
        const FOUR_COUNT_RECEIPT: &str =
            "d423f72d816ac6145c7553623a26e99f67fd59db8e83ab228a89ede8698ce8af";
        const FIVE_COUNT_ARTIFACT: u64 = 14_735_122_440;
        const FIVE_COUNT_RECEIPT: &str =
            "d711f34b0c83b54b41b147921b9601fe999b74ccaec8823b6dceadcd6d9fc545";
        const CANDLE_FOUR_COUNT_ARTIFACT: u64 = 15_286_332_977;
        const CANDLE_FOUR_COUNT_RECEIPT: &str =
            "8ad25202a879d59fd8144589b808c150652fb0d4c3c54905d9b12a4c1c05db57";
        if self.artifact_id == CANDLE_FOUR_COUNT_ARTIFACT
            || self.receipt_sha256 == CANDLE_FOUR_COUNT_RECEIPT
        {
            return self.artifact_id == CANDLE_FOUR_COUNT_ARTIFACT
                && self.receipt_sha256 == CANDLE_FOUR_COUNT_RECEIPT
                && self.inference_revision == "d7f6cbabb41cccb1718d898dc7620248d168dffc"
                && self.axes.artifact_sha256
                    == "07b97210d192459c6e29a60810a9611b29c4794532b8f160853ba871631fac19"
                && (2..=5).contains(&self.axes.references)
                && !self.accepted
                && self.count_accepted == Some(true)
                && self.recovery_certificate_sha256.is_none()
                && self.platform == "windows"
                && matches!(&self.bounds, PhysicalBounds::WindowsJobAndWddm { capture_adapter, device: Envelope::MeasuredAggregate {..}, device_interval,.. }
                    if capture_adapter.cuda_uuid == "GPU-e4b79931-7be6-f216-460a-f5405cfafffe"
                        && capture_adapter.luid == "luid_0x00000000_0x0001e268" && capture_adapter.node_mask == 1
                        && device_interval.is_some() == (self.axes.references == 2));
        }
        for (artifact, receipt, revision) in [
            (
                FOUR_COUNT_ARTIFACT,
                FOUR_COUNT_RECEIPT,
                "f5c9ff80acd00334fd668e4ecc8d56be3347affd",
            ),
            (
                FIVE_COUNT_ARTIFACT,
                FIVE_COUNT_RECEIPT,
                "4fdd13cce7f590be0aed3c52a73a9cea9e6d1b54",
            ),
        ] {
            if self.artifact_id != artifact && self.receipt_sha256 != receipt {
                continue;
            }
            let (certificate, interval) = match (artifact, self.axes.references) {
                (FOUR_COUNT_ARTIFACT, 2 | 4) | (FIVE_COUNT_ARTIFACT, 2 | 4 | 5) => (None, false),
                (FIVE_COUNT_ARTIFACT, 6) => (None, true),
                (FOUR_COUNT_ARTIFACT, 3) => (
                    Some("c18632894d2d40c7d2b0eea519657714d873a611ca9e6f0845b0809dab4a024d"),
                    true,
                ),
                (FOUR_COUNT_ARTIFACT, 5) => (
                    Some("bd8567c64d120f24e9821747d94b63faec3e5919930ce65dccb5a79f7df86fe7"),
                    true,
                ),
                (FIVE_COUNT_ARTIFACT, 3) => (
                    Some("ca4696364a2a4c951b76f58879e0d25b7e48fdd4d6df5d9e7b605c313cbfd02d"),
                    true,
                ),
                _ => return false,
            };
            return self.artifact_id == artifact
                && self.receipt_sha256 == receipt
                && self.inference_revision == revision
                && !self.accepted
                && self.count_accepted == Some(certificate.is_none())
                && self.recovery_certificate_sha256.as_deref() == certificate
                && self.platform == "windows"
                && matches!(&self.bounds, PhysicalBounds::WindowsJobAndWddm { capture_adapter, device: Envelope::MeasuredAggregate {..}, device_interval,.. }
                    if capture_adapter.cuda_uuid == "GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0"
                        && capture_adapter.luid == "luid_0x00000000_0x0001f603" && capture_adapter.node_mask == 1
                        && device_interval.is_some() == interval);
        }
        if self.count_accepted.is_some() {
            return false;
        }
        match self.recovery_certificate_sha256.as_deref() {
            None => {
                self.accepted
                    && self.artifact_id != ARCHIVED_SIX_ARTIFACT
                    && self.receipt_sha256 != ARCHIVED_SIX_RECEIPT
            }
            Some(certificate) => {
                !self.accepted
                    && certificate == RECOVERY_CERTIFICATE
                    && self.platform == "windows"
                    && self.axes.references == 6
                    && self.artifact_id == ARCHIVED_SIX_ARTIFACT
                    && self.receipt_sha256 == ARCHIVED_SIX_RECEIPT
                    && self.inference_revision == "7f6c4cca3fc053030bd71f0bfce6886adb762eb6"
            }
        }
    }

    fn qualify(self) -> Result<QualifiedWitness, String> {
        if !self.source_accepted()
            || !self.post_execution_verified
            || self.guard_exit_code != 0
            || self.artifact_id == 0
            || !valid_hex(&self.receipt_sha256, 64)
            || !valid_hex(&self.guard_policy_sha256, 64)
            || !valid_hex(&self.inference_revision, 40)
            || !valid_hex(&self.axes.artifact_sha256, 64)
            || self.device.trim().is_empty()
            || self.runtime.trim().is_empty()
            || !(2..=6).contains(&self.axes.references)
            || self.axes.windows.is_empty()
            || self.prompt_tokens.len()
                != if self.axes.classifier_free_guidance {
                    2
                } else {
                    1
                }
            || self.prompt_tokens.iter().any(|tokens| *tokens != 512)
        {
            return Err("incomplete SCAIL-2 physical capture or unverified native source".into());
        }
        let (host, device, unified, decode_cap, device_total_mib) =
            match (self.platform.as_str(), self.axes.backend, self.bounds) {
                (
                    "macos",
                    Scail2FitBackend::Mlx,
                    PhysicalBounds::DarwinLifetimeFootprint {
                        unified,
                        mlx_decode_budget_bytes,
                    },
                ) if mlx_decode_budget_bytes > 0 => (
                    0,
                    0,
                    unified.price(self.axes.floor_unified_bytes)?,
                    Some(mlx_decode_budget_bytes),
                    None,
                ),
                (
                    "windows",
                    Scail2FitBackend::Cuda,
                    PhysicalBounds::WindowsJobAndWddm {
                        host,
                        device,
                        capture_adapter,
                        device_total_mib,
                        device_interval,
                    },
                ) if capture_adapter.valid()
                    && device_total_mib > 0
                    && (self.accepted
                        || self.count_accepted == Some(true)
                        || device_interval.is_some())
                    && (device_interval.is_none()
                        || matches!(device, Envelope::MeasuredAggregate { .. })) =>
                {
                    (
                        host.price(self.axes.floor_host_bytes)?,
                        device.price(self.axes.floor_device_bytes)?,
                        0,
                        None,
                        Some(device_total_mib),
                    )
                }
                _ => {
                    return Err(
                        "capture has no verified physical bounds for this platform and provider"
                            .into(),
                    )
                }
            };
        let class = HostClass::new(&self.device, &self.runtime, device_total_mib)
            .filter(|class| class.device == self.device && class.runtime == self.runtime)
            .ok_or("capture has no exact hardware class")?;
        Ok(QualifiedWitness {
            platform: self.platform,
            inference_revision: self.inference_revision,
            class,
            artifact_id: self.artifact_id,
            evidence_sha256: self.receipt_sha256,
            witness: Scail2FitWitness {
                axes: self.axes,
                text_tokens: 512,
                gross_host_bytes: host,
                gross_device_bytes: device,
                gross_unified_bytes: unified,
                mlx_decode_budget_bytes: decode_cap,
            },
        })
    }
}

pub(super) fn qualify_index(bytes: &[u8], approved: &str) -> Result<Vec<QualifiedWitness>, String> {
    if sceneworks_core::hashing::sha256_bytes(bytes) != approved {
        return Err("SCAIL-2 physical capture index differs from its approved digest".into());
    }
    let captures: Vec<Capture> = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    captures.into_iter().map(Capture::qualify).collect()
}

pub(super) fn packaged() -> crate::WorkerResult<&'static [QualifiedWitness]> {
    static ROWS: OnceLock<Result<Vec<QualifiedWitness>, String>> = OnceLock::new();
    ROWS.get_or_init(|| qualify_index(INDEX, APPROVED_INDEX_SHA256))
        .as_ref()
        .map(Vec::as_slice)
        .map_err(|e| {
            crate::WorkerError::InvalidPayload(format!(
                "invalid SCAIL-2 plural memory evidence: {e}"
            ))
        })
}

#[test]
fn historical_revision_preserves_prices_and_remains_integrity_bound() {
    use serde_json::{json, Value};
    let mut capture = serde_json::from_slice::<Vec<Value>>(INDEX)
        .unwrap()
        .remove(0);
    capture["artifact_id"] = json!(123);
    capture["receipt_sha256"] = json!("a".repeat(64));
    capture["accepted"] = json!(true);
    capture["count_accepted"] = Value::Null;
    capture["recovery_certificate_sha256"] = Value::Null;
    capture["inference_revision"] = json!("1".repeat(40));
    let bytes = serde_json::to_vec(&vec![capture.clone()]).unwrap();
    let approved = sceneworks_core::hashing::sha256_bytes(&bytes);
    let original = qualify_index(&bytes, &approved).unwrap().remove(0);
    assert_eq!(original.inference_revision, "1".repeat(40));

    capture["inference_revision"] = json!("2".repeat(40));
    let historical = serde_json::to_vec(&vec![capture.clone()]).unwrap();
    assert!(qualify_index(&historical, &approved).is_err());
    let historical = qualify_index(
        &historical,
        &sceneworks_core::hashing::sha256_bytes(&historical),
    )
    .unwrap()
    .remove(0);
    assert_eq!(historical.inference_revision, "2".repeat(40));
    assert!(historical.covers(capture["platform"].as_str().unwrap(), 2));
    assert_eq!(
        historical.witness.gross_host_bytes,
        original.witness.gross_host_bytes
    );
    assert_eq!(
        historical.witness.gross_device_bytes,
        original.witness.gross_device_bytes
    );
    assert_eq!(
        historical.witness.gross_unified_bytes,
        original.witness.gross_unified_bytes
    );
    assert_eq!(
        historical.witness.mlx_decode_budget_bytes,
        original.witness.mlx_decode_budget_bytes
    );

    for (field, value) in [
        ("inference_revision", json!("malformed")),
        ("guard_exit_code", json!(125)),
    ] {
        let mut invalid = capture.clone();
        invalid[field] = value;
        let invalid = serde_json::to_vec(&vec![invalid]).unwrap();
        assert!(
            qualify_index(&invalid, &sceneworks_core::hashing::sha256_bytes(&invalid)).is_err()
        );
    }
}

#[test]
fn packaged_historical_evidence_covers_every_plural_count() {
    let rows = packaged().unwrap();
    for platform in ["macos", "windows"] {
        for count in 2..=6 {
            assert!(
                rows.iter().any(|r| r.covers(platform, count)),
                "{platform} {count}"
            );
        }
    }
}

#[test]
fn packaged_mlx_evidence_matches_the_chip_on_any_supported_macos_not_the_capture_build() {
    let rows = packaged().unwrap();
    let quotes = |device: &str, version: &str| {
        let host = HostClass::new(device, version, None).unwrap();
        (2..=6)
            .filter(|count| {
                rows.iter()
                    .any(|r| r.covers("macos", *count) && r.matches_host(&host))
            })
            .count()
    };
    let capture = rows
        .iter()
        .find(|r| r.platform == "macos")
        .expect("packaged MLX evidence");
    // The capture build is recorded, but a Mac on another build or release still qualifies.
    assert!(macos_product_version(&capture.class.runtime).is_none());
    for version in ["26.2", "26.10", "27.0.1", "27.1"] {
        assert_eq!(quotes(&capture.class.device, version), 5, "{version}");
    }
    for version in ["26.1", "26.0.1", capture.class.runtime.as_str()] {
        assert_eq!(quotes(&capture.class.device, version), 0, "{version}");
    }
    assert_eq!(quotes("Apple M4 Max", "27.0.1"), 0);
    let discrete = HostClass::new(&capture.class.device, "27.0.1", Some(97_887)).unwrap();
    assert!(!rows
        .iter()
        .any(|r| r.platform == "macos" && r.matches_host(&discrete)));
}

#[test]
fn packaged_cuda_evidence_matches_the_hardware_class_not_the_capture_card() {
    use serde_json::{json, Value};
    let class = |device: &str, runtime: &str, mib| HostClass::new(device, runtime, mib).unwrap();
    let rtx = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition";
    let host = class(rtx, "596.36", Some(97_887));
    let priced = |rows: &[QualifiedWitness], host: &HostClass| {
        (2..=6)
            .flat_map(|count| {
                rows.iter()
                    .filter(move |r| r.covers("windows", count) && r.matches_host(host))
                    .map(move |r| {
                        let w = &r.witness;
                        (
                            count,
                            r.artifact_id,
                            r.evidence_sha256.clone(),
                            w.axes.references,
                            w.gross_host_bytes,
                            w.gross_device_bytes,
                        )
                    })
            })
            .collect::<Vec<_>>()
    };
    let packaged = packaged().unwrap();
    let gpu0 = priced(packaged, &host);
    assert!((2..=6).all(|count| gpu0.iter().any(|q| q.0 == count)));
    // An ordinary accepted capture on another identical card (or a renumbered LUID after a
    // reboot) prices the same host class. Partially accepted original archives retain their
    // immutable card attribution: source qualification must reject changes to that provenance.
    let mut moved = serde_json::from_slice::<Vec<Value>>(INDEX).unwrap();
    for row in moved
        .iter_mut()
        .filter(|r| r["platform"] == "windows" && r["accepted"] == true)
    {
        row["bounds"]["capture_adapter"] = json!({"cuda_uuid":"GPU-e4b79931-7be6-f216-460a-f5405cfafffe",
            "luid":"luid_0x00000000_0x0002a1c4", "node_mask":2});
    }
    let moved = serde_json::to_vec(&moved).unwrap();
    let moved = qualify_index(&moved, &sceneworks_core::hashing::sha256_bytes(&moved)).unwrap();
    assert_eq!(priced(&moved, &host), gpu0);
    // Every other class axis still refuses.
    for other in [
        class(
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            "596.36",
            Some(97_887),
        ),
        class(rtx, "596.36", Some(48_943)),
        class(rtx, "591.44", Some(97_887)),
        class(rtx, "596.36", None),
    ] {
        assert!(priced(packaged, &other).is_empty(), "{other:?}");
    }
    // A CUDA capture without its card capacity has no hardware class.
    let mut rows = serde_json::from_slice::<Vec<Value>>(INDEX).unwrap();
    let windows = rows
        .iter()
        .position(|r| r["platform"] == "windows")
        .unwrap();
    for total in [None, Some(json!(0))] {
        let bounds = rows[windows]["bounds"].as_object_mut().unwrap();
        match &total {
            Some(value) => bounds.insert("device_total_mib".into(), value.clone()),
            None => bounds.remove("device_total_mib"),
        };
        let bytes = serde_json::to_vec(&rows).unwrap();
        assert!(qualify_index(&bytes, &sceneworks_core::hashing::sha256_bytes(&bytes)).is_err());
    }
}

#[test]
fn original_candle_archive_qualifies_only_its_four_accepted_counts() {
    use serde_json::{json, Value};

    let mut row = serde_json::from_slice::<Vec<Value>>(INDEX)
        .unwrap()
        .into_iter()
        .find(|row| row["platform"] == "windows")
        .unwrap();
    row["artifact_id"] = json!(15_286_332_977_u64);
    row["receipt_sha256"] =
        json!("8ad25202a879d59fd8144589b808c150652fb0d4c3c54905d9b12a4c1c05db57");
    row["inference_revision"] = json!("d7f6cbabb41cccb1718d898dc7620248d168dffc");
    row["accepted"] = json!(false);
    row["count_accepted"] = json!(true);
    row.as_object_mut()
        .unwrap()
        .remove("recovery_certificate_sha256");
    row["axes"]["artifact_sha256"] =
        json!("07b97210d192459c6e29a60810a9611b29c4794532b8f160853ba871631fac19");
    row["bounds"]["capture_adapter"] = json!({
        "cuda_uuid": "GPU-e4b79931-7be6-f216-460a-f5405cfafffe",
        "luid": "luid_0x00000000_0x0001e268",
        "node_mask": 1,
    });

    for count in 2..=6 {
        let mut capture = row.clone();
        capture["axes"]["references"] = json!(count);
        capture["bounds"]["device_interval"] = if count == 2 {
            json!("load_through_completed_rgb")
        } else {
            Value::Null
        };
        let capture: Capture = serde_json::from_value(capture).unwrap();
        assert_eq!(capture.source_accepted(), count <= 5);
    }

    row["axes"]["references"] = json!(2);
    row["bounds"]["device_interval"] = json!("load_through_completed_rgb");
    for (field, value) in [
        ("accepted", json!(true)),
        ("count_accepted", json!(false)),
        ("artifact_id", json!(15_286_332_976_u64)),
        ("receipt_sha256", json!("0".repeat(64))),
    ] {
        let mut altered = row.clone();
        altered[field] = value;
        let rejected: Capture = serde_json::from_value(altered).unwrap();
        assert!(!rejected.source_accepted(), "{field}");
    }
    for (field, value) in [
        (
            "cuda_uuid",
            json!("GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0"),
        ),
        ("luid", json!("luid_0x00000000_0x0002a1c4")),
        ("node_mask", json!(2)),
    ] {
        let mut altered = row.clone();
        altered["bounds"]["capture_adapter"][field] = value;
        let rejected: Capture = serde_json::from_value(altered).unwrap();
        assert!(!rejected.source_accepted(), "capture_adapter.{field}");
    }
}

#[test]
fn continuation_keeps_each_original_count_and_its_own_certificate() {
    use serde_json::{json, Value};
    let certificates = [
        "c18632894d2d40c7d2b0eea519657714d873a611ca9e6f0845b0809dab4a024d",
        "bd8567c64d120f24e9821747d94b63faec3e5919930ce65dccb5a79f7df86fe7",
    ];
    let original = serde_json::from_slice::<Vec<Value>>(INDEX)
        .unwrap()
        .remove(0);
    let mut row = original.clone();
    row["platform"] = json!("windows");
    row["axes"]["backend"] = json!("cuda");
    row["artifact_id"] = json!(14_725_116_132_u64);
    row["receipt_sha256"] =
        json!("d423f72d816ac6145c7553623a26e99f67fd59db8e83ab228a89ede8698ce8af");
    row["inference_revision"] = json!("f5c9ff80acd00334fd668e4ecc8d56be3347affd");
    row["accepted"] = json!(false);
    let measured = json!({"basis":"measured_aggregate", "observed_peak_bytes":1,"classified_peak_bytes":1,
                          "co_live_extra_bytes":0,"uncertainty_allowance_bytes":0,"review_sha256":"1".repeat(64)});
    row["bounds"] = json!({"measurement":"windows_job_and_wddm", "device":measured, "host":measured,
        "capture_adapter":{"cuda_uuid":"GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0",
                           "luid":"luid_0x00000000_0x0001f603", "node_mask":1}, "device_total_mib":97887});
    let accepted = |value: &Value| {
        serde_json::from_value::<Capture>(value.clone())
            .unwrap()
            .source_accepted()
    };
    let mut full = row.clone();
    full["artifact_id"] = json!(14_735_122_440_u64);
    full["inference_revision"] = json!("4fdd13cce7f590be0aed3c52a73a9cea9e6d1b54");
    full["receipt_sha256"] =
        json!("d711f34b0c83b54b41b147921b9601fe999b74ccaec8823b6dceadcd6d9fc545");
    for count in 2..=6 {
        let mut r = full.clone();
        r["axes"]["references"] = json!(count);
        r["count_accepted"] = json!(count != 3);
        if count == 3 {
            r["recovery_certificate_sha256"] =
                json!("ca4696364a2a4c951b76f58879e0d25b7e48fdd4d6df5d9e7b605c313cbfd02d");
        }
        if matches!(count, 3 | 6) {
            r["bounds"]["device_interval"] = json!("load_through_completed_rgb");
        }
        assert!(accepted(&r));
        let mut crossed = r.clone();
        crossed["recovery_certificate_sha256"] = json!(certificates[0]);
        assert!(!accepted(&crossed));
        let mut crossed = r.clone();
        crossed["artifact_id"] = row["artifact_id"].clone();
        assert!(!accepted(&crossed));
        let mut crossed = r.clone();
        crossed["count_accepted"] = json!(count == 3);
        assert!(!accepted(&crossed));
        if matches!(count, 3 | 6) {
            r["bounds"]
                .as_object_mut()
                .unwrap()
                .remove("device_interval");
        } else {
            r["bounds"]["device_interval"] = json!("load_through_completed_rgb");
        }
        assert!(!accepted(&r));
    }
    for count in 2..=5 {
        let mut r = row.clone();
        r["axes"]["references"] = json!(count);
        let ordinary = count % 2 == 0;
        r["count_accepted"] = json!(ordinary);
        if !ordinary {
            r["recovery_certificate_sha256"] = json!(certificates[(count - 3) / 2]);
            r["bounds"]["device_interval"] = json!("load_through_completed_rgb");
        }
        assert!(accepted(&r));
        for (name, crossed) in [
            ("artifact_id", json!(1)),
            ("receipt_sha256", json!("0".repeat(64))),
            ("inference_revision", json!("0".repeat(40))),
            ("count_accepted", json!(!ordinary)),
            ("accepted", json!(true)),
        ] {
            let mut invalid = r.clone();
            invalid[name] = crossed;
            assert!(!accepted(&invalid), "{count} {name}");
        }
        let mut crossed = r.clone();
        crossed["recovery_certificate_sha256"] = json!(if count == 3 {
            certificates[1]
        } else {
            certificates[0]
        });
        assert!(!accepted(&crossed));
        if !ordinary {
            r.as_object_mut()
                .unwrap()
                .remove("recovery_certificate_sha256");
            assert!(!accepted(&r));
            r["accepted"] = json!(true);
            r.as_object_mut().unwrap().remove("count_accepted");
            r["bounds"]
                .as_object_mut()
                .unwrap()
                .remove("device_interval");
            assert!(!accepted(&r));
        }
    }
}
