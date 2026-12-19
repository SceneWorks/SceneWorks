//! Typed, fail-closed reader for the promoted memory-calibration evidence bundle.
//!
//! The canonical bundle is compiled into `sceneworks-core`. This keeps the same evidence bytes
//! available to desktop and remote workers without relying on the repository-only `docs/` path at
//! runtime. Admission consumers own policy; this module only parses and classifies evidence.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

/// Schema v6 (epic 18755) adds the LTX-2.5 target axes — `target.transformerVariant`,
/// `target.decoder`, and typed `quality.audio` — to the record and source-session shapes. The
/// additions are purely additive, but every shape here is `deny_unknown_fields`, so a v5 *reader*
/// rejects a v6 document outright; the version bump is what keeps that rejection legible instead
/// of surfacing as an unknown-field parse error.
///
/// Schema v5 (sc-18864) REMOVES the per-phase `deviceBytes` and `wiredBytes` counters. Both
/// adapters emitted them as verbatim copies of `allocatorBytes`, so a v4 record could — and every
/// committed MLX record did — assert wired residency above the probed wired ceiling as a pure
/// artifact of that aliasing. A v4 bundle is not upgradeable in place by a reader (it carries no
/// way to tell a measured field from an aliased one), and its aliased counters fail `EvidenceBundle`'s
/// `deny_unknown_fields` parse outright.
///
/// Schema v4 added the required per-record `loadShape` axis.
///
/// TOOLING CONSTANTS, NOT A RUNTIME GATE (sc-22738). The packaged bundle is asserted to carry these
/// versions by `cargo test` (`packaged_bundle_uses_the_current_schema_before_entry_calibration_fans_out`)
/// and the harness stamps them; [`load_bundle`] does NOT compare them. A bundle whose version fields
/// drifted but whose records still parse and validate serves those records exactly as a current one
/// would — version drift is a re-capture signal for the probe tooling, never a runtime demotion.
pub const MEMORY_CALIBRATION_SCHEMA_VERSION: u32 = 6;
pub const MEMORY_CALIBRATION_HARNESS_VERSION: &str = "sceneworks-memory-v5";
/// ABI paired by the manifest/query side of the reader.
///
/// Callers must supply the manifest's ABI together with its fingerprint. Exact source revisions
/// remain captured provenance; the ABI/fingerprint pair owns SceneWorks invalidation without
/// rewriting the already-promoted producer contract.
///
/// ABI 3 tracks `gen_core::MEMORY_CALIBRATION_ABI`: calibration identities, run
/// contexts, evidence keys, and therefore these receipts are keyed by the typed materialization
/// [`LoadShapeKey`] plus exact request reference cardinality. Older records are intentionally
/// stale because neither edit cardinality nor eager/deferred materialization is interchangeable.
/// A worker-side lockstep test asserts this constant equals gen-core's.
pub const MEMORY_CALIBRATION_ABI: u32 = 3;
/// The per-provider inference compile-closure digests, compiled in (sc-17774).
///
/// Probe tooling uses this one currency mechanism for every provider. New runtime/estimate
/// metadata separately records the linked inference revision from `inference_provenance`;
/// captured evidence keeps its actual producer revision. Neither revision nor closure currency
/// changes runtime admission (sc-22738).
pub const PACKAGED_INFERENCE_PROVIDER_CLOSURES: &str =
    include_str!("../../../config/inference-provider-closures.json");

/// The live closure digest for one `(backend, provider)` lane, or `None` when it is not declared.
///
/// Keyed by BOTH because a provider id is not unique: `krea_2_turbo_control` exists on mlx
/// (`mlx-gen-krea`) and on candle (`candle-gen-krea`), which are different code paths that must
/// never be compared against each other.
///
/// A RE-CAPTURE SIGNAL FOR THE PROBE TOOLING, NEVER A RUNTIME INPUT (sc-22738). The runtime
/// admission seam — `mlx_fit_gate`, `candle_memory_strategy`, `vram_gate`, `krea_control_fit`,
/// `video_admission`, `memory_strategy` — does not call this and carries no field to compare it
/// against: a measured record is admitted exactly as if it were current whether or not its
/// provider's closure has since moved, because a fix to shared engine code touches nearly every
/// closure and shipping it must neither wait on hours of re-measurement nor silently move what a
/// live request gets. The scripts that decide what to re-capture (`measure-memory-catalog.mjs`,
/// `stale-lane-report.mjs`, `generate-memory-matrix.mjs`) read the same ledger from JavaScript;
/// this accessor exists for tests that stamp fixtures at the declared digest.
///
/// `None` is a real answer: the lane carries no currency term, so nobody derived what code its
/// measurements were taken against (sc-22512, epic requirement E8: absence never blocks).
pub fn packaged_closure_digest(backend: &str, provider: &str) -> Option<String> {
    serde_json::from_str::<Value>(PACKAGED_INFERENCE_PROVIDER_CLOSURES)
        .ok()?
        .get("providers")?
        .get(format!("{backend}:{provider}"))?
        .get("digest")?
        .as_str()
        .map(str::to_owned)
}

pub const PACKAGED_MEMORY_CALIBRATION_EVIDENCE: &str =
    include_str!("../../../docs/generated/memory-calibration-evidence.json");

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "RawEvidenceBundle")]
pub struct EvidenceBundle {
    pub schema_version: u32,
    pub harness_version: String,
    pub source_sessions: Vec<SourceSession>,
    /// Legacy residency/allocator evidence only. Accounting observations can never reach fit readers.
    pub records: Vec<EvidenceRecord>,
    pub observed_accounting_records: Vec<OwnedAccountingRecord>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RawEvidenceBundle {
    schema_version: u32,
    harness_version: String,
    #[serde(default)]
    source_sessions: Vec<SourceSession>,
    records: Vec<Value>,
}

/// Typed observation retained by the bundle but deliberately excluded from legacy fit records.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnedAccountingRecord {
    pub accounting: crate::memory_anchor::OwnedProcessAccountingEvidence,
    pub recipe: crate::memory_anchor::ObservedExecutionRecipe,
    pub recipe_sha256: String,
    pub operating_conditions: crate::memory_anchor::ObservedOperatingConditions,
    // Private non-memory metadata projection shares completion/quality/lifecycle validation.
    // Its explicit null is NOT measured telemetry and never enters EvidenceBundle.records.
    metadata: EvidenceRecord,
}

impl OwnedAccountingRecord {
    pub fn id(&self) -> &str {
        &self.metadata.id
    }
    pub fn target(&self) -> &Target {
        &self.metadata.target
    }

    fn validate(&self) -> Result<(), String> {
        crate::memory_anchor::validate_accounting_context(
            &self.metadata.target.model_id,
            &self.recipe,
            &self.accounting,
            &self.operating_conditions,
        )?;
        if self.metadata.backend != Backend::Candle
            || !matches!(
                self.metadata.target.provider.as_str(),
                "flux3_klein" | "flux3_klein_base"
            )
            || self.recipe.provider != self.metadata.target.provider
            || self.recipe.tier != self.metadata.target.tier
            || !matches!(self.metadata.observed_memory, RequiredNullable::Null)
            || self.recipe_sha256
                != crate::memory_anchor::accounting_digest(
                    "flux3_observed_execution_recipe_v1\0",
                    &serde_json::to_value(&self.recipe).map_err(|error| error.to_string())?,
                )
            || self.recipe.measured_strategy_sha256
                != crate::memory_anchor::accounting_digest(
                    "flux3_observed_memory_strategy_v1\0",
                    &serde_json::to_value(&self.metadata.strategy)
                        .map_err(|error| error.to_string())?,
                )
            || self
                .metadata
                .diagnostics
                .as_ref()
                .is_some_and(|diagnostics| {
                    diagnostics
                        .measurements
                        .iter()
                        .any(|measurement| measurement.name.ends_with("DevicePeakDelta"))
                })
        {
            return Err(
                "accounting record identity/recipe/strategy binding or legacy alias is invalid"
                    .into(),
            );
        }
        // Strict typed evidence must validate BEFORE skipping only the unavailable legacy counters.
        validate_record_metadata(&self.metadata, true)
    }
}

impl TryFrom<RawEvidenceBundle> for EvidenceBundle {
    type Error = String;
    fn try_from(raw: RawEvidenceBundle) -> Result<Self, Self::Error> {
        let mut records = Vec::new();
        let mut observed_accounting_records = Vec::new();
        for mut value in raw.records {
            if value.get("measurementKind").is_none() {
                records.push(serde_json::from_value(value).map_err(|error| error.to_string())?);
                continue;
            }
            let object = value
                .as_object_mut()
                .ok_or("accounting record must be an object")?;
            if object
                .remove("measurementKind")
                .and_then(|value| value.as_str().map(str::to_owned))
                .as_deref()
                != Some("windows-owned-process-accounting-v1")
                || object.contains_key("observedMemory")
            {
                return Err("unknown accounting kind or legacy observedMemory alias".into());
            }
            let mut take = |key: &str| {
                object
                    .remove(key)
                    .ok_or_else(|| format!("accounting record lacks {key}"))
            };
            let accounting = serde_json::from_value(take("ownedProcessMemory")?)
                .map_err(|error| error.to_string())?;
            let recipe = serde_json::from_value(take("observedExecutionRecipe")?)
                .map_err(|error| error.to_string())?;
            let recipe_sha256 = serde_json::from_value(take("observedExecutionRecipeSha256")?)
                .map_err(|error| error.to_string())?;
            let operating_conditions = serde_json::from_value(take("observedOperatingConditions")?)
                .map_err(|error| error.to_string())?;
            // Only an internal metadata projection: absent legacy counters never become zero or
            // accounting aliases. The strict legacy shape still rejects every unknown field.
            object.insert("observedMemory".into(), Value::Null);
            let metadata = serde_json::from_value(value).map_err(|error| error.to_string())?;
            observed_accounting_records.push(OwnedAccountingRecord {
                accounting,
                recipe,
                recipe_sha256,
                operating_conditions,
                metadata,
            });
        }
        Ok(Self {
            schema_version: raw.schema_version,
            harness_version: raw.harness_version,
            source_sessions: raw.source_sessions,
            records,
            observed_accounting_records,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EvidenceRecord {
    pub id: String,
    pub logical_case_id: String,
    pub status: RecordStatus,
    pub evidence_scope: EvidenceScope,
    pub backend: Backend,
    pub repositories: Repositories,
    pub hardware: Hardware,
    pub artifact: Artifact,
    pub target: Target,
    pub fixture: String,
    pub strategy: Strategy,
    /// Exact intra-phase materialization shape this record was measured under (schema v4 /
    /// calibration ABI 2). Mirrors `gen_core::LoadShape`; this crate keeps its own spelling
    /// because it deliberately has no gen-core dependency.
    pub load_shape: LoadShapeKey,
    pub sweep: Sweep,
    pub scenarios: Vec<Scenario>,
    pub predicted_peak_bytes: RequiredNullable<PredictedPeakBytes>,
    pub observed_memory: RequiredNullable<ObservedMemory>,
    pub quality: Quality,
    pub negative_mutation: RequiredNullable<NegativeMutation>,
    pub loadability: Loadability,
    pub diagnostics: Option<Diagnostics>,
    pub derivation: Option<EvidenceDerivation>,
    pub source_provenance: Option<SourceProvenance>,
    /// SW-6138: the shared-card admission census a Candle capture ran under
    /// (`packages/schemas/memory-calibration.schema.json` `$defs.coTenantCensus`). Audit evidence
    /// only: it is outside the record identity and no admission consumer reads it.
    #[serde(default)]
    pub co_tenant_census: Option<Value>,
    pub calibration_fingerprint: String,
    pub captured_at: String,
    pub harness_version: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SourceSession {
    pub id: String,
    pub kind: SourceSessionKind,
    pub command: String,
    pub source_path: String,
    pub captured_at: String,
    pub repositories: Repositories,
    pub hardware: SourceHardware,
    pub target: Option<SourceTarget>,
    pub stdout_sha256: String,
    pub inputs: Vec<SourceInput>,
    pub outputs: Vec<SourceOutput>,
    pub claims: Vec<SourceClaim>,
    pub result: SourceResult,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SourceInput {
    pub role: SourceInputRole,
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub repository: String,
    pub resolved_revision: String,
    pub variant: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceInputRole {
    Base,
    Control,
    Adapter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceSessionKind {
    PhysicalCuda,
    PhysicalMlx,
    UnitTest,
    StaticAnalysis,
    Comparison,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceProvenance {
    PhysicalMlxV1,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceHardware {
    pub probe: String,
    pub memory_bytes: u64,
    /// Source-session hardware is the schema's extensible `hardwareBase`, not one of the closed
    /// production-record hardware arms. Preserve backend-specific probe receipts (CUDA identity,
    /// driver/runtime versions, or future MLX metadata) while validation continues to require the
    /// two portable base fields. Keeping the extensions flattened mirrors JSON Schema's deliberate
    /// lack of `additionalProperties: false` on `hardwareBase` without loosening `SourceSession`.
    #[serde(flatten, default)]
    pub extensions: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SourceTarget {
    pub tier: String,
    pub mode: String,
    pub overlay: String,
    pub transformer_variant: Option<Ltx25TransformerVariant>,
    pub decoder: Option<Ltx25Decoder>,
    pub rung: StrategyRung,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ltx25TransformerVariant {
    Distilled,
    Dev,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ltx25Decoder {
    Conv,
    #[serde(rename = "diffvae")]
    DiffVae,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SourceOutput {
    pub role: Option<SourceOutputRole>,
    pub path: String,
    pub sha256: String,
    pub bytes: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceOutputRole {
    Request,
    SelectedRgb,
    ReferenceRgb,
    SelectedAv,
    ReferenceAv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceClaim {
    Memory,
    Quality,
    NegativeMutation,
    Lifecycle,
    Loadability,
    Overlay,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceResult {
    Passed,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EvidenceDerivation {
    pub memory: DerivationRef,
    pub quality: DerivationRef,
    pub negative_mutation: DerivationRef,
    pub lifecycle: DerivationRef,
    pub loadability: DerivationRef,
    pub overlay: DerivationRef,
    pub justification: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DerivationRef {
    pub kind: DerivationKind,
    pub source_session_ids: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DerivationKind {
    Direct,
    ConservativeUpperBound,
    IdenticalComponent,
    SharedImplementation,
}

/// Materialization shape a record was measured under. The two spellings are the persisted-JSON
/// forms of `gen_core::LoadShape`'s variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadShapeKey {
    EagerMaterialization,
    DeferredMaterialization,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordStatus {
    Complete,
    RuntimeComplete,
    Gated,
    NegativeComplete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceScope {
    Authoritative,
    Candidate,
    Fixture,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Mlx,
    Candle,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Repositories {
    pub scene_works: GitState,
    pub inference: GitState,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GitState {
    pub revision: String,
    pub dirty: bool,
    pub matrix_source_revision: Option<String>,
    /// Digest of the measured provider's inference compile closure at `revision` (sc-17774).
    ///
    /// This — not `revision` — is the currency term. `revision` stays as capture provenance so a
    /// record can still say where it came from, but comparing it was what demoted every provider's
    /// measurements on any inference commit, including commits to a different model entirely.
    ///
    /// Optional in the type so a bundle can be parsed and diagnosed; [`EvidenceBundle::evidence_for`]
    /// refuses a record without one rather than falling back to revision equality.
    pub closure_digest: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Hardware {
    Cuda(CudaHardware),
    Mlx(MlxHardware),
}

impl Hardware {
    fn memory_bytes(&self) -> u64 {
        match self {
            Self::Cuda(hardware) => hardware.memory_bytes,
            Self::Mlx(hardware) => hardware.memory_bytes,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CudaHardware {
    pub probe: String,
    pub memory_bytes: u64,
    pub device_id: String,
    pub name: String,
    pub compute_capability: String,
    pub driver_version: String,
    pub runtime_version: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MlxHardware {
    pub probe: String,
    pub memory_bytes: u64,
    pub model: String,
    pub chip: String,
    pub os_version: String,
    pub metal_device: String,
    pub mlx_memory_limit_bytes: u64,
    pub wired_limit_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Artifact {
    pub repository: String,
    pub resolved_revision: String,
    pub variant: String,
    pub inventory_sha256: Option<String>,
    /// SW-F363: the overlay artifact a `lora` capture installed beside the base artifact.
    pub overlay: Option<OverlayArtifact>,
}

/// The LoRA (or other overlay) file one capture installed: repository, revision and file.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OverlayArtifact {
    pub repository: String,
    pub resolved_revision: String,
    pub file: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Target {
    pub model_id: String,
    pub provider: String,
    pub tier: String,
    pub mode: String,
    /// Explicit conditioning cardinality for new reference-bearing captures. Older records omit it.
    pub reference_count: Option<u32>,
    pub overlay: String,
    /// LTX-2.5's two transformer checkpoints are different memory workloads. Required for
    /// `ltx_2_5` records; absent for older families whose target identity predates this axis.
    pub transformer_variant: Option<Ltx25TransformerVariant>,
    /// LTX-2.5's ConvVAE and DiffVAE have different decode paths and ladder compositions.
    /// Required for `ltx_2_5` records; absent for unrelated families.
    pub decoder: Option<Ltx25Decoder>,
    /// SW-F363: which regime anchor of its cell this capture is (the plan key's fourth segment).
    /// Absent on a base-row capture — every record written before the axis existed.
    pub anchor_regime: Option<AnchorRegime>,
    pub geometry: Geometry,
}

/// The identity network is part of these catalog models' native workload, rather than an
/// optional overlay on a plain backbone. Only the two dedicated reference routes qualify.
pub fn is_native_identity_target(
    model_id: &str,
    provider: &str,
    mode: &str,
    overlay: &str,
) -> bool {
    mode == "character_image"
        && overlay == "identity"
        && matches!(
            (model_id, provider),
            ("instantid_realvisxl", "instantid") | ("pulid_flux_dev", "pulid_flux")
        )
}

/// The adapter emits these facts only after the admitted generator executes its actual
/// reference-conditioned request with the corresponding loaded identity bundle.
pub(crate) fn identity_runtime_resident_bytes(record: &EvidenceRecord) -> Option<u64> {
    let target = &record.target;
    if record.status != RecordStatus::RuntimeComplete
        || !is_native_identity_target(
            &target.model_id,
            &target.provider,
            &target.mode,
            &target.overlay,
        )
        || target.reference_count != Some(1)
        || record.quality.result != Some(QualityResult::Passed)
        || record.loadability.result != LoadabilityResult::Passed
        || !record.scenarios.iter().any(|scenario| {
            scenario.name == ScenarioName::Overlay && scenario.result == ScenarioResult::Passed
        })
    {
        return None;
    }
    let diagnostics = record.diagnostics.as_ref()?;
    if diagnostics.execution != DiagnosticsExecution::Executed {
        return None;
    }
    let measurement = |name: &str, unit: &str| {
        let mut rows = diagnostics
            .measurements
            .iter()
            .filter(|row| row.name == name);
        let row = rows.next()?;
        (rows.next().is_none() && row.unit == unit).then_some(row.value)
    };
    if measurement("nativeIdentityExecuted", "count") != Some(1)
        || measurement("referenceImages", "count") != Some(1)
    {
        return None;
    }
    measurement("identityResidentBytes", "bytes").filter(|bytes| *bytes > 0)
}

/// The three regime anchors a cell may carry beside its derivation anchor (SW-F363): the
/// two-anchor memory-evidence rule's lowest- and highest-memory fits, plus one overlay witness.
/// `packages/schemas/memory-anchor-plan.schema.json` closes the plan-key suffix to exactly these.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorRegime {
    /// No memory optimization engaged.
    Resident,
    /// Every optimization the provider contract implements, engaged at once.
    Optimized,
    /// The base composition with one LoRA installed through `LoadSpec::adapters`.
    Lora,
    /// The resident composition at a strictly larger geometry than its cell's: the second measured
    /// size the image law fits resident activation growth from.
    ResidentLarge,
}

impl AnchorRegime {
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Optimized => "optimized",
            Self::Lora => "lora",
            Self::ResidentLarge => "resident_large",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Geometry {
    pub width: u32,
    pub height: u32,
    pub batch: u32,
    pub frames: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Strategy {
    pub rung: StrategyRung,
    pub engaged_rungs: Vec<StrategyRung>,
    pub parameters: Map<String, Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrategyRung {
    Resident,
    StagedResidency,
    BoundedDecode,
    BoundedAttention,
    BoundedTransformerResidency,
}

impl StrategyRung {
    pub const ALL: [Self; 5] = [
        Self::Resident,
        Self::StagedResidency,
        Self::BoundedDecode,
        Self::BoundedAttention,
        Self::BoundedTransformerResidency,
    ];
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Sweep {
    pub axes: Vec<SweepAxis>,
    pub cases: Vec<SweepCase>,
    pub range_verified: bool,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SweepAxis {
    pub parameter: String,
    pub tested_values: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SweepCase {
    pub parameters: Map<String, Value>,
    pub result: SweepResult,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SweepResult {
    Passed,
    Failed,
    NotRun,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Scenario {
    pub name: ScenarioName,
    pub result: ScenarioResult,
    pub reason: Option<String>,
    pub predicted_bytes: Option<u64>,
    pub effective_budget_bytes: Option<u64>,
    pub cleanup_verified: Option<bool>,
    pub warm_follow_up_passed: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioName {
    ExactFit,
    UnknownBudget,
    StaleEvidence,
    WarmRepeat,
    Cancel,
    Error,
    Loadability,
    Overlay,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioResult {
    Passed,
    Failed,
    NotApplicable,
    NotRun,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum PredictedPeakBytes {
    Full(FullPredictedPeakBytes),
    RuntimeOverall(RuntimePredictedPeakBytes),
}

impl PredictedPeakBytes {
    pub fn overall(&self) -> u64 {
        match self {
            Self::Full(value) => value.overall,
            Self::RuntimeOverall(value) => value.overall,
        }
    }

    pub fn full(&self) -> Option<&FullPredictedPeakBytes> {
        match self {
            Self::Full(value) => Some(value),
            Self::RuntimeOverall(_) => None,
        }
    }

    pub fn full_mut(&mut self) -> Option<&mut FullPredictedPeakBytes> {
        match self {
            Self::Full(value) => Some(value),
            Self::RuntimeOverall(_) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FullPredictedPeakBytes {
    pub conditioning: u64,
    pub denoise: u64,
    pub decode: u64,
    pub overall: u64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RuntimePredictedPeakBytes {
    pub overall: u64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum ObservedMemory {
    Full(PhaseMetrics),
    RuntimeOverall(RuntimeObservedMemory),
}

impl ObservedMemory {
    pub fn full(&self) -> Option<&PhaseMetrics> {
        match self {
            Self::Full(value) => Some(value),
            Self::RuntimeOverall(_) => None,
        }
    }

    pub fn full_mut(&mut self) -> Option<&mut PhaseMetrics> {
        match self {
            Self::Full(value) => Some(value),
            Self::RuntimeOverall(_) => None,
        }
    }

    /// The NON-RECLAIMABLE residency high-water mark — the only observed quantity that may be
    /// compared against a hardware ceiling.
    ///
    /// This used to read `overall.device_bytes`, which the adapters emitted as a copy of
    /// `allocatorBytes` = peak-active + end-of-phase cache. That sum is an upper bound across TWO
    /// INSTANTS, so it legitimately exceeds physical memory on a capture that completed — every
    /// committed LTX record reported 142.6 GB against a 137.4 GB host and was refused promotion
    /// for it (sc-18864). The allocator cache is released under pressure; the live arrays are not.
    pub fn overall_non_reclaimable_bytes(&self) -> u64 {
        match self {
            Self::Full(value) => value.overall.active_bytes,
            Self::RuntimeOverall(value) => value.overall.active_bytes,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RuntimeObservedMemory {
    pub overall: RuntimeObservedOverall,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RuntimeObservedOverall {
    pub active_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PhaseMetrics {
    pub conditioning: Phase,
    pub denoise: Phase,
    pub decode: Phase,
    pub overall: Phase,
}

/// One phase's memory counters, each a SINGLE named backend reading or a derived function of two.
///
/// `deny_unknown_fields` plus the absence of `device_bytes` / `wired_bytes` is what makes
/// `wiredBytes > wiredLimitBytes` UNREPRESENTABLE rather than merely rejected: schemaVersion 5
/// carries no wired field, and the wired-eligible residency is derived from
/// [`Phase::non_reclaimable_bytes`], which cannot diverge from the active peak.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Phase {
    /// MLX `get_peak_memory()` / CUDA `nvidia-smi memory.used` delta — the peak live residency.
    pub active_bytes: u64,
    /// Derived: `active_bytes + reclaimable_bytes`, an upper bound on co-existence across two
    /// instants. [`validate_phase_metrics`] enforces the identity.
    pub allocator_bytes: u64,
    /// MLX `get_cache_memory()` at the phase boundary / CUDA 0 — elastic, never charged as wired.
    pub reclaimable_bytes: u64,
}

impl Phase {
    /// The residency that must physically fit, and the only figure a hardware or wired ceiling may
    /// be checked against. The allocator cache is reclaimed under pressure, so it is excluded.
    pub fn non_reclaimable_bytes(&self) -> u64 {
        self.active_bytes
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Quality {
    pub contract: Option<String>,
    pub identical_inputs: Option<bool>,
    pub identical_latents: Option<bool>,
    /// How many warm passes the capture ran after its measured render (sc-22738). `Some(0)` is a
    /// video-lane receipt whose determinism comparison was NOT run: `result` is `not_run` and the
    /// comparison figures are absent, and the runtime-complete validator accepts exactly that
    /// shape rather than refusing the record or reading a synthetic zero. Absent on every record
    /// captured before the declaration existed, which keeps the previous requirements.
    pub warm_passes: Option<u32>,
    pub result: Option<QualityResult>,
    pub maximum_error: Option<f64>,
    pub mean_error: Option<f64>,
    pub root_mean_square_error: Option<f64>,
    pub maximum_error_threshold: Option<f64>,
    pub mean_error_threshold: Option<f64>,
    pub root_mean_square_error_threshold: Option<f64>,
    pub audio: Option<AudioQuality>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AudioQuality {
    pub result: QualityResult,
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub sample_count: u64,
    pub selected_pcm_sha256: String,
    pub reference_pcm_sha256: String,
    pub maximum_absolute_error: f64,
    pub mean_absolute_error: f64,
    pub root_mean_square_error: f64,
    pub maximum_absolute_error_threshold: f64,
    pub mean_absolute_error_threshold: f64,
    pub root_mean_square_error_threshold: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityResult {
    Passed,
    Failed,
    NotRun,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NegativeMutation {
    pub parameters: Option<Map<String, Value>>,
    pub measured: Option<bool>,
    pub result: Option<NegativeMutationResult>,
    pub maximum_error: Option<f64>,
    pub mean_error: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NegativeMutationResult {
    FailedAsExpected,
    NotRun,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Loadability {
    pub result: LoadabilityResult,
    pub resolved_path_fingerprint: RequiredNullable<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadabilityResult {
    Passed,
    Failed,
    NotRun,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Diagnostics {
    pub adapter: String,
    pub execution: DiagnosticsExecution,
    pub blockers: Vec<String>,
    pub measurements: Vec<DiagnosticMeasurement>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticsExecution {
    Executed,
    GatedBeforeExecution,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DiagnosticMeasurement {
    pub name: String,
    pub unit: String,
    pub value: u64,
}

/// A required JSON field which may explicitly be `null`.
#[derive(Debug, Clone, PartialEq)]
pub enum RequiredNullable<T> {
    Null,
    Value(T),
}

impl<'de, T> Deserialize<'de> for RequiredNullable<T>
where
    T: DeserializeOwned,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Option::<T>::deserialize(deserializer).map(|value| match value {
            Some(value) => Self::Value(value),
            None => Self::Null,
        })
    }
}

#[derive(Debug)]
pub enum BundleLoadError {
    Json(serde_json::Error),
    Invalid(String),
}

impl fmt::Display for BundleLoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => write!(formatter, "invalid memory-calibration JSON: {error}"),
            Self::Invalid(message) => {
                write!(formatter, "invalid memory-calibration evidence: {message}")
            }
        }
    }
}

impl std::error::Error for BundleLoadError {}

/// Parse and validate a bundle. Well-formed records are served regardless of the bundle's or the
/// records' `schemaVersion` / `harnessVersion` stamps (sc-22738): those stamps tell the probe
/// tooling what to re-capture and are pinned against the packaged file by tests, but a reader that
/// demoted every record on a version drift would be a currency gate in the runtime, which this
/// repository has none of. What still fails here is a bundle that does not PARSE or does not
/// VALIDATE — a malformed record is not a measurement of anything.
pub fn load_bundle(source: &str) -> Result<EvidenceBundle, BundleLoadError> {
    let bundle: EvidenceBundle = serde_json::from_str(source).map_err(BundleLoadError::Json)?;
    validate_bundle(&bundle).map_err(BundleLoadError::Invalid)?;
    Ok(bundle)
}

/// Load the exact bundle compiled into the product.
pub fn load_packaged_bundle() -> Result<EvidenceBundle, BundleLoadError> {
    load_bundle(PACKAGED_MEMORY_CALIBRATION_EVIDENCE)
}

#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationBinding {
    pub abi: u32,
    /// Materialization shape the manifest's opt-in claims its receipts were measured under.
    /// Compared record-by-record; a mismatch is [`EvidenceMismatchReason::LoadShape`].
    pub load_shape: LoadShapeKey,
    pub fingerprint: String,
    pub scene_works_revision: String,
    pub matrix_source_revision: String,
    /// Capture provenance only — NEVER compared (sc-17774).
    pub inference_revision: String,
    /// The provider compile-closure digest the manifest binding was measured under (sc-17774).
    ///
    /// CAPTURE PROVENANCE ONLY since sc-22738: neither [`EvidenceBundle::evidence_for`] nor any
    /// runtime selector compares it against the record's digest or against the live packaged
    /// closure. A moved closure is what the probe tooling re-captures on
    /// (`scripts/stale-lane-report.mjs`); it never changes what a live request is admitted at.
    pub inference_closure_digest: String,
    pub artifact_repository: String,
    pub artifact_resolved_revision: String,
    pub artifact_variant: String,
    pub resolved_path_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvidenceQuery {
    pub backend: Backend,
    pub model_id: String,
    pub provider: String,
    pub tier: String,
    pub mode: String,
    pub overlay: String,
    pub transformer_variant: Option<Ltx25TransformerVariant>,
    pub decoder: Option<Ltx25Decoder>,
    pub geometry: Geometry,
    pub rung: StrategyRung,
    pub parameters: Map<String, Value>,
    pub calibration: CalibrationBinding,
}

/// Why a record that matches the query's cell is nonetheless not the measurement the manifest
/// binding cites. Every reason is an IDENTITY mismatch — a different ABI, materialization shape,
/// provider-declared calibration campaign, receipt provenance, or artifact bytes — i.e. the record
/// measured something other than what would run. None of them is a currency term: the provider's
/// inference compile closure is deliberately absent (sc-22738), so a record captured under a
/// closure that has since moved verifies exactly as a fresh capture would.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvidenceMismatchReason {
    CalibrationAbi,
    LoadShape,
    CalibrationFingerprint,
    /// A Qwen q4/bf16 MLX record omitted the physical MLX receipt required by SC-18353. Before
    /// sc-22738 this was asked only of closure-current records; it is now asked of every one,
    /// because it is a statement about how the number was measured, not about when.
    PhysicalMlxProvenance,
    ArtifactRepository,
    ArtifactResolvedRevision,
    ArtifactVariant,
    ResolvedPathFingerprint,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EvidenceVerdict<'a> {
    Verified(&'a EvidenceRecord),
    Mismatch(EvidenceMismatchReason),
    OutOfEnvelope,
    Unknown,
}

impl EvidenceBundle {
    /// Find exact, authoritative evidence for a prospective gate decision.
    ///
    /// Geometry and strategy parameters are contained only by exact equality with the record target
    /// and a passed executed sweep case. No substring, list-inclusion, interpolation, or pixel-area
    /// approximation is accepted.
    pub fn evidence_for(&self, query: &EvidenceQuery) -> EvidenceVerdict<'_> {
        let mut candidates = self
            .records
            .iter()
            .filter(|record| {
                matches!(
                    record.status,
                    RecordStatus::Complete | RecordStatus::RuntimeComplete
                ) && record.evidence_scope == EvidenceScope::Authoritative
                    && record.backend == query.backend
                    && record.target.model_id == query.model_id
                    && record.target.provider == query.provider
                    && record.target.tier == query.tier
                    && record.target.mode == query.mode
                    && record.target.overlay == query.overlay
                    && record.target.transformer_variant == query.transformer_variant
                    && record.target.decoder == query.decoder
                    && record.strategy.rung == query.rung
            })
            .peekable();
        if candidates.peek().is_none() {
            return EvidenceVerdict::Unknown;
        }
        if query.calibration.abi != MEMORY_CALIBRATION_ABI {
            return EvidenceVerdict::Mismatch(EvidenceMismatchReason::CalibrationAbi);
        }

        let mut saw_matching_identity = false;
        let mut mismatched = None;
        for record in candidates {
            // sc-22738: `record.repositories.inference.closure_digest` is deliberately not read
            // here. The closure digest is capture provenance the probe tooling keys re-captures on;
            // comparing it against the binding (or the live ledger) would make a moved closure
            // demote this record, which the runtime must never do.
            let mismatch = if record.load_shape != query.calibration.load_shape {
                Some(EvidenceMismatchReason::LoadShape)
            } else if record.calibration_fingerprint != query.calibration.fingerprint {
                Some(EvidenceMismatchReason::CalibrationFingerprint)
            } else if record.backend == Backend::Mlx
                && record.target.model_id == "qwen_image"
                && matches!(record.target.tier.as_str(), "q4" | "bf16")
                && record.source_provenance != Some(SourceProvenance::PhysicalMlxV1)
            {
                Some(EvidenceMismatchReason::PhysicalMlxProvenance)
            } else if record.artifact.repository != query.calibration.artifact_repository {
                Some(EvidenceMismatchReason::ArtifactRepository)
            } else if record.artifact.resolved_revision
                != query.calibration.artifact_resolved_revision
            {
                Some(EvidenceMismatchReason::ArtifactResolvedRevision)
            } else if record.artifact.variant != query.calibration.artifact_variant {
                Some(EvidenceMismatchReason::ArtifactVariant)
            } else if !matches!(
                &record.loadability.resolved_path_fingerprint,
                RequiredNullable::Value(value)
                    if value == &query.calibration.resolved_path_fingerprint
            ) {
                Some(EvidenceMismatchReason::ResolvedPathFingerprint)
            } else {
                None
            };
            if let Some(reason) = mismatch {
                mismatched.get_or_insert(reason);
                continue;
            }
            saw_matching_identity = true;

            let exact_geometry = record.target.geometry == query.geometry;
            let passed_exact_case = record.sweep.range_verified
                && record.sweep.cases.iter().any(|case| {
                    case.result == SweepResult::Passed && case.parameters == query.parameters
                });
            if exact_geometry && passed_exact_case {
                return EvidenceVerdict::Verified(record);
            }
        }

        if saw_matching_identity {
            EvidenceVerdict::OutOfEnvelope
        } else if let Some(reason) = mismatched {
            EvidenceVerdict::Mismatch(reason)
        } else {
            EvidenceVerdict::Unknown
        }
    }
}

/// Memory quantities used by admission after a verified MLX cell has been selected.
///
/// `peak_bytes` is the larger of the producer's predicted whole-request peak and the measured,
/// non-reclaimable wired high-water mark. `foreign_reserve_bytes` is the part of unified memory the
/// captured MLX limits deliberately left outside the process. Keeping these terms separate prevents
/// the dedicated-VRAM allocator slack used by Candle from being mistaken for macOS/foreign demand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlxAdmissionEnvelope {
    pub peak_bytes: u64,
    pub observed_non_reclaimable_wired_bytes: u64,
    /// Physical unified memory on the capture host. The foreign reserve is a HOST-policy share of
    /// this capacity, not model memory: carrying its absolute 128 GiB-host byte count onto a 48 GiB
    /// host would reserve memory that does not exist there.
    pub capture_host_bytes: u64,
    pub foreign_reserve_bytes: u64,
}

impl MlxAdmissionEnvelope {
    /// Smallest physical unified-memory size that can satisfy this exact cell under the captured
    /// host-reserve policy.
    ///
    /// Below the capture host, runtime preserves the capture's foreign-reserve *ratio*. Solving
    /// `peak + ceil(reserve * host / capture) <= host` gives
    /// `ceil(peak * capture / (capture - reserve))`. At and above the capture host, runtime keeps
    /// the captured reserve absolute instead of speculating that foreign demand grows forever.
    ///
    /// This is the shared runtime/UI bridge. Intermediate products use `u128`; corrupt,
    /// impossible, or unrepresentable evidence fails conservatively.
    pub fn required_host_bytes(self) -> u64 {
        self.required_host_bytes_for_peak(self.peak_bytes)
    }

    /// The static minimum host boundary for an alternate effective peak, such as a stale-widened
    /// peak. This keeps the reserve policy identical while allowing the caller's evidence grading
    /// policy to remain authoritative.
    pub fn required_host_bytes_for_peak(self, peak_bytes: u64) -> u64 {
        if self.capture_host_bytes == 0 {
            return u64::MAX;
        }

        let absolute_requirement = peak_bytes.saturating_add(self.foreign_reserve_bytes);
        if self.foreign_reserve_bytes >= self.capture_host_bytes {
            return absolute_requirement;
        }

        let denominator = u128::from(self.capture_host_bytes - self.foreign_reserve_bytes);
        let numerator = u128::from(peak_bytes) * u128::from(self.capture_host_bytes);
        let proportional_requirement =
            numerator.saturating_add(denominator.saturating_sub(1)) / denominator;
        let proportional_requirement = u64::try_from(proportional_requirement).unwrap_or(u64::MAX);

        if proportional_requirement <= self.capture_host_bytes {
            proportional_requirement
        } else {
            absolute_requirement
        }
    }

    pub fn fits_host_bytes(self, host_bytes: u64) -> bool {
        self.required_host_bytes() <= host_bytes
    }

    /// Foreign host-policy reserve normalized to `host_bytes`, rounded up so a smaller live host is
    /// never given more process memory than the capture host's process-ceiling ratio permits.
    ///
    /// MLX still receives the resulting absolute process ceiling at runtime. This only translates
    /// the capture host's reserve ratio; it does not weaken the allocator limit or reinterpret the
    /// model peak.
    pub fn foreign_reserve_for_host_bytes(self, host_bytes: u64) -> u64 {
        if self.capture_host_bytes == 0 {
            return u64::MAX;
        }
        // A measurement cannot prove that foreign demand grows on a larger machine. Preserve its
        // captured absolute reserve there; normalization exists to avoid carrying an impossible
        // large-host reserve onto a smaller host.
        if host_bytes >= self.capture_host_bytes {
            return self.foreign_reserve_bytes;
        }
        let numerator = u128::from(self.foreign_reserve_bytes) * u128::from(host_bytes);
        let denominator = u128::from(self.capture_host_bytes);
        let scaled = numerator.saturating_add(denominator.saturating_sub(1)) / denominator;
        u64::try_from(scaled).unwrap_or(u64::MAX)
    }

    pub fn required_host_bytes_for(self, host_bytes: u64) -> u64 {
        self.peak_bytes
            .saturating_add(self.foreign_reserve_for_host_bytes(host_bytes))
    }

    pub fn fits_scaled_host_bytes(self, host_bytes: u64) -> bool {
        self.required_host_bytes_for(host_bytes) <= host_bytes
    }
}

impl EvidenceRecord {
    /// Derive the verified MLX admission envelope from counters carried by the evidence contract.
    ///
    /// No constant is introduced here. The usable process ceiling is the smaller of the captured
    /// MLX memory and wired limits; the remainder of physical unified memory is foreign resident
    /// demand. Reclaimable allocator bytes are not charged as wired residency.
    pub fn mlx_admission_envelope(&self) -> Option<MlxAdmissionEnvelope> {
        let Hardware::Mlx(hardware) = &self.hardware else {
            return None;
        };
        let RequiredNullable::Value(predicted) = &self.predicted_peak_bytes else {
            return None;
        };
        let predicted = predicted.full()?;
        let RequiredNullable::Value(observed) = &self.observed_memory else {
            return None;
        };
        let observed = observed.full()?;
        let process_ceiling = hardware
            .mlx_memory_limit_bytes
            .min(hardware.wired_limit_bytes)
            .min(hardware.memory_bytes);
        let foreign_reserve_bytes = hardware.memory_bytes.saturating_sub(process_ceiling);
        let non_reclaimable_wired = observed.overall.non_reclaimable_bytes();
        Some(MlxAdmissionEnvelope {
            peak_bytes: predicted.overall.max(non_reclaimable_wired),
            observed_non_reclaimable_wired_bytes: non_reclaimable_wired,
            capture_host_bytes: hardware.memory_bytes,
            foreign_reserve_bytes,
        })
    }
}

fn validate_bundle(bundle: &EvidenceBundle) -> Result<(), String> {
    let mut sessions = BTreeMap::new();
    let mut inventory_inputs = BTreeMap::<(SourceInputRole, String), &SourceInput>::new();
    for session in &bundle.source_sessions {
        validate_source_session(session)?;
        if sessions.insert(session.id.as_str(), session).is_some() {
            return Err(format!("duplicate source session {}", session.id));
        }
        if session.kind == SourceSessionKind::StaticAnalysis && session.target.is_none() {
            for input in &session.inputs {
                let key = (input.role, input.variant.clone());
                if let Some(existing) = inventory_inputs.insert(key, input) {
                    if existing != input {
                        return Err(format!(
                            "inventory sessions disagree on exact {:?}/{} input identity",
                            input.role, input.variant
                        ));
                    }
                }
            }
        }
    }
    for record in &bundle.records {
        validate_record(record)?;
        validate_derivation(record, &sessions, &inventory_inputs)?;
    }
    for observation in &bundle.observed_accounting_records {
        observation.validate()?;
        validate_derivation(&observation.metadata, &sessions, &inventory_inputs)?;
    }
    Ok(())
}

fn validate_source_session(session: &SourceSession) -> Result<(), String> {
    if !has_prefixed_hex(&session.id, "ims-", 20) {
        return Err("source session id must be ims- plus 20 lowercase hex digits".to_owned());
    }
    require_nonempty(&session.command, "sourceSession.command")?;
    require_nonempty(&session.source_path, "sourceSession.sourcePath")?;
    if !is_normalized_calibration_path(&session.source_path)
        || !session.source_path.ends_with(".log")
    {
        return Err(format!("{} has an invalid sourcePath", session.id));
    }
    require_nonempty(&session.hardware.probe, "sourceSession.hardware.probe")?;
    if session.hardware.memory_bytes == 0 {
        return Err(format!(
            "{} hardware.memoryBytes must be positive",
            session.id
        ));
    }
    if !is_rfc3339_datetime(&session.captured_at) {
        return Err(format!("{} capturedAt is not RFC 3339", session.id));
    }
    if !is_sha256(&session.stdout_sha256) {
        return Err(format!(
            "{} stdoutSha256 must be lowercase SHA-256",
            session.id
        ));
    }
    if session.claims.is_empty()
        || session
            .claims
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .len()
            != session.claims.len()
    {
        return Err(format!("{} claims must be nonempty and unique", session.id));
    }
    validate_git_state(&session.repositories.scene_works, false, &session.id)?;
    validate_git_state(&session.repositories.inference, false, &session.id)?;
    for input in &session.inputs {
        require_nonempty(&input.path, "sourceSession.inputs.path")?;
        require_nonempty(&input.repository, "sourceSession.inputs.repository")?;
        require_nonempty(
            &input.resolved_revision,
            "sourceSession.inputs.resolvedRevision",
        )?;
        require_nonempty(&input.variant, "sourceSession.inputs.variant")?;
        if input.bytes == 0 || !is_sha256(&input.sha256) {
            return Err(format!("{} has an invalid source input", session.id));
        }
    }
    let requires_exact_inputs = session.claims.iter().any(|claim| {
        matches!(
            claim,
            SourceClaim::Loadability | SourceClaim::Quality | SourceClaim::NegativeMutation
        )
    });
    if requires_exact_inputs && session.inputs.is_empty() {
        return Err(format!(
            "{} artifact claims require exact inputs",
            session.id
        ));
    }
    if let Some(target) = &session.target {
        let has_base = session
            .inputs
            .iter()
            .any(|input| input.role == SourceInputRole::Base && input.variant == target.tier);
        let has_overlay = match target.overlay.as_str() {
            "control" => session
                .inputs
                .iter()
                .any(|input| input.role == SourceInputRole::Control),
            "lora" => session
                .inputs
                .iter()
                .any(|input| input.role == SourceInputRole::Adapter),
            _ => true,
        };
        if requires_exact_inputs && (!has_base || !has_overlay) {
            return Err(format!(
                "{} artifact claim is missing its exact tier/overlay inputs",
                session.id
            ));
        }
    }
    let mut physical_output_roles = BTreeSet::new();
    let mut physical_output_paths = BTreeSet::new();
    let source_directory = session
        .source_path
        .rsplit_once('/')
        .map(|(parent, _)| parent);
    if session.kind == SourceSessionKind::PhysicalMlx && session.outputs.len() != 3 {
        return Err(format!(
            "{} physical MLX session requires exactly request plus selected/reference RGB or A/V outputs",
            session.id
        ));
    }
    for output in &session.outputs {
        require_nonempty(&output.path, "sourceSession.outputs.path")?;
        if session.kind == SourceSessionKind::PhysicalMlx {
            if !is_normalized_calibration_path(&output.path) {
                return Err(format!(
                    "{} physical MLX output has an invalid repository path",
                    session.id
                ));
            }
            let role = output
                .role
                .ok_or_else(|| format!("{} physical MLX output is missing its role", session.id))?;
            let bytes = output.bytes.ok_or_else(|| {
                format!(
                    "{} physical MLX output is missing its byte count",
                    session.id
                )
            })?;
            if bytes == 0 {
                return Err(format!(
                    "{} physical MLX output byte count must be positive",
                    session.id
                ));
            }
            if !physical_output_roles.insert(role) {
                return Err(format!(
                    "{} physical MLX session repeats an output role",
                    session.id
                ));
            }
            if !physical_output_paths.insert(output.path.as_str()) {
                return Err(format!(
                    "{} physical MLX session repeats an output path",
                    session.id
                ));
            }
            let output_directory = output.path.rsplit_once('/').map(|(parent, _)| parent);
            if output_directory != source_directory {
                return Err(format!(
                    "{} physical MLX outputs must share the source directory",
                    session.id
                ));
            }
            match role {
                SourceOutputRole::Request => {
                    let expected = format!(
                        "{}/{}.request.json",
                        source_directory.unwrap_or_default(),
                        session.id
                    );
                    if output.path != expected {
                        return Err(format!(
                            "{} request receipt must be named from the session id",
                            session.id
                        ));
                    }
                }
                SourceOutputRole::SelectedRgb | SourceOutputRole::ReferenceRgb => {
                    physical_mlx_rgb_metadata(output)?;
                }
                SourceOutputRole::SelectedAv | SourceOutputRole::ReferenceAv => {
                    physical_mlx_av_metadata(output)?;
                }
            }
        }
        if !is_sha256(&output.sha256) {
            return Err(format!(
                "{} output sha256 must be lowercase SHA-256",
                session.id
            ));
        }
    }
    let rgb_roles = BTreeSet::from([
        SourceOutputRole::Request,
        SourceOutputRole::SelectedRgb,
        SourceOutputRole::ReferenceRgb,
    ]);
    let av_roles = BTreeSet::from([
        SourceOutputRole::Request,
        SourceOutputRole::SelectedAv,
        SourceOutputRole::ReferenceAv,
    ]);
    if session.kind == SourceSessionKind::PhysicalMlx
        && physical_output_roles != rgb_roles
        && physical_output_roles != av_roles
    {
        return Err(format!(
            "{} physical MLX session must contain request plus an exact selected/reference RGB or A/V pair",
            session.id
        ));
    }
    if session.kind == SourceSessionKind::PhysicalMlx {
        let expected_source = format!(
            "{}/{}.log",
            source_directory.unwrap_or_default(),
            session.id
        );
        if session.source_path != expected_source {
            return Err(format!(
                "{} physical MLX sourcePath must be named from the session id",
                session.id
            ));
        }
    }
    Ok(())
}

fn physical_mlx_rgb_metadata(output: &SourceOutput) -> Result<(String, u32, u32), String> {
    let role = match output.role {
        Some(SourceOutputRole::SelectedRgb) => "selected_rgb",
        Some(SourceOutputRole::ReferenceRgb) => "reference_rgb",
        _ => return Err("physical MLX RGB receipt has a non-RGB role".to_owned()),
    };
    let file_name = output.path.rsplit('/').next().unwrap_or_default();
    let stem = file_name
        .strip_suffix(".rgb")
        .ok_or_else(|| format!("physical MLX {role} receipt must end in .rgb"))?;
    // `get(..27)` rather than `&stem[..27]`: the path is untrusted bundle text, and a multibyte
    // byte 27 would panic the slice instead of failing the receipt closed.
    let logical_case_id = stem
        .get(..27)
        .filter(|prefix| has_prefixed_hex(prefix, "implan-", 20))
        .ok_or_else(|| format!("physical MLX {role} receipt must begin with its logical case id"))?
        .to_owned();
    let remainder = stem[27..]
        .strip_prefix(&format!("-{role}-"))
        .ok_or_else(|| format!("physical MLX {role} receipt path has the wrong role"))?;
    let (dimensions, content_sha256) = remainder
        .split_once('-')
        .ok_or_else(|| format!("physical MLX {role} receipt path is missing its digest"))?;
    let (width, height) = dimensions
        .split_once('x')
        .ok_or_else(|| format!("physical MLX {role} receipt path is missing dimensions"))?;
    let width = width
        .parse::<u32>()
        .map_err(|_| format!("physical MLX {role} receipt width is invalid"))?;
    let height = height
        .parse::<u32>()
        .map_err(|_| format!("physical MLX {role} receipt height is invalid"))?;
    let expected_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| format!("physical MLX {role} receipt dimensions overflow"))?;
    if width == 0 || height == 0 || output.bytes != Some(expected_bytes) {
        return Err(format!(
            "physical MLX {role} receipt byte count does not match its dimensions"
        ));
    }
    if !is_sha256(content_sha256) || content_sha256 != output.sha256 {
        return Err(format!(
            "physical MLX {role} receipt digest does not match its content-addressed path"
        ));
    }
    Ok((logical_case_id, width, height))
}

fn physical_mlx_av_metadata(output: &SourceOutput) -> Result<(String, u32, u32, u32), String> {
    let role = match output.role {
        Some(SourceOutputRole::SelectedAv) => "selected_av",
        Some(SourceOutputRole::ReferenceAv) => "reference_av",
        _ => return Err("physical MLX A/V receipt has a non-A/V role".to_owned()),
    };
    let file_name = output.path.rsplit('/').next().unwrap_or_default();
    let stem = file_name
        .strip_suffix(".avbin")
        .ok_or_else(|| format!("physical MLX {role} receipt must end in .avbin"))?;
    // `get(..27)` rather than `&stem[..27]`: see the RGB sibling — an untrusted multibyte path
    // must fail the receipt, not panic the reader.
    let logical_case_id = stem
        .get(..27)
        .filter(|prefix| has_prefixed_hex(prefix, "implan-", 20))
        .ok_or_else(|| format!("physical MLX {role} receipt must begin with its logical case id"))?
        .to_owned();
    let remainder = stem[27..]
        .strip_prefix(&format!("-{role}-"))
        .ok_or_else(|| format!("physical MLX {role} receipt path has the wrong role"))?;
    let (dimensions, framed_digest) = remainder
        .split_once('-')
        .ok_or_else(|| format!("physical MLX {role} receipt path is missing geometry"))?;
    let (width, height) = dimensions
        .split_once('x')
        .ok_or_else(|| format!("physical MLX {role} receipt path is missing dimensions"))?;
    let (frames, content_sha256) = framed_digest
        .strip_prefix('f')
        .and_then(|value| value.split_once('-'))
        .ok_or_else(|| format!("physical MLX {role} receipt path is missing frames or digest"))?;
    let width = width
        .parse::<u32>()
        .map_err(|_| format!("physical MLX {role} receipt width is invalid"))?;
    let height = height
        .parse::<u32>()
        .map_err(|_| format!("physical MLX {role} receipt height is invalid"))?;
    let frames = frames
        .parse::<u32>()
        .map_err(|_| format!("physical MLX {role} receipt frame count is invalid"))?;
    // An A/V payload's size is not geometry-derivable (the audio track's length is not implied by
    // width/height/frames), so unlike the RGB sibling there is no exactness check — but the
    // receipt still has to CARRY a size. `bytes == Some(0)` alone let a `null` through, which is
    // an incomplete receipt claiming to attest a rendered clip.
    if width == 0 || height == 0 || frames == 0 || output.bytes.is_none_or(|bytes| bytes == 0) {
        return Err(format!(
            "physical MLX {role} receipt dimensions are invalid"
        ));
    }
    if !is_sha256(content_sha256) || content_sha256 != output.sha256 {
        return Err(format!(
            "physical MLX {role} receipt digest does not match its content-addressed path"
        ));
    }
    Ok((logical_case_id, width, height, frames))
}

fn validate_physical_mlx_outputs_against_record(
    record: &EvidenceRecord,
    session: &SourceSession,
) -> Result<(), String> {
    // A typed audio comparison is selected-versus-REFERENCE PCM, so it is coupled to the
    // `reference_av` receipt, not to the A/V kind as such: a single-render video session
    // (sc-22738) carries a `selected_av` receipt and no audio comparison, and a session may not
    // carry a reference without a selected render to compare it against.
    let has_selected_av = session
        .outputs
        .iter()
        .any(|output| output.role == Some(SourceOutputRole::SelectedAv));
    let has_reference_av = session
        .outputs
        .iter()
        .any(|output| output.role == Some(SourceOutputRole::ReferenceAv));
    if has_reference_av && !has_selected_av {
        return Err(format!(
            "{} physical MLX reference_av receipt has no selected_av render to compare against",
            record.id
        ));
    }
    if has_reference_av != record.quality.audio.is_some() {
        return Err(format!(
            "{} physical MLX reference A/V receipt and typed audio quality must be present together",
            record.id
        ));
    }
    if let Some(audio) = &record.quality.audio {
        validate_audio_quality(audio, &record.id)?;
    }
    for output in &session.outputs {
        if matches!(
            output.role,
            Some(SourceOutputRole::SelectedRgb | SourceOutputRole::ReferenceRgb)
        ) {
            let (logical_case_id, width, height) = physical_mlx_rgb_metadata(output)?;
            if logical_case_id != record.logical_case_id
                || width != record.target.geometry.width
                || height != record.target.geometry.height
            {
                return Err(format!(
                    "{} physical MLX RGB receipt does not match its logical case geometry",
                    record.id
                ));
            }
        }
        if matches!(
            output.role,
            Some(SourceOutputRole::SelectedAv | SourceOutputRole::ReferenceAv)
        ) {
            let (logical_case_id, width, height, frames) = physical_mlx_av_metadata(output)?;
            if logical_case_id != record.logical_case_id
                || width != record.target.geometry.width
                || height != record.target.geometry.height
                || frames != record.target.geometry.frames
            {
                return Err(format!(
                    "{} physical MLX A/V receipt does not match its logical case geometry",
                    record.id
                ));
            }
        }
    }
    Ok(())
}

fn validate_audio_quality(audio: &AudioQuality, id: &str) -> Result<(), String> {
    let finite_nonnegative = [
        audio.maximum_absolute_error,
        audio.mean_absolute_error,
        audio.root_mean_square_error,
        audio.maximum_absolute_error_threshold,
        audio.mean_absolute_error_threshold,
        audio.root_mean_square_error_threshold,
    ]
    .into_iter()
    .all(|value| value.is_finite() && value >= 0.0);
    if audio.result != QualityResult::Passed
        || audio.sample_rate_hz == 0
        || audio.channels == 0
        || audio.sample_count == 0
        || !is_sha256(&audio.selected_pcm_sha256)
        || !is_sha256(&audio.reference_pcm_sha256)
        || !finite_nonnegative
        || audio.maximum_absolute_error > audio.maximum_absolute_error_threshold
        || audio.mean_absolute_error > audio.mean_absolute_error_threshold
        || audio.root_mean_square_error > audio.root_mean_square_error_threshold
    {
        return Err(format!("{id} audio quality evidence is invalid"));
    }
    Ok(())
}

fn is_normalized_calibration_path(value: &str) -> bool {
    value.starts_with("docs/calibration/")
        && value
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
}

fn validate_derivation(
    record: &EvidenceRecord,
    sessions: &BTreeMap<&str, &SourceSession>,
    inventory_inputs: &BTreeMap<(SourceInputRole, String), &SourceInput>,
) -> Result<(), String> {
    let requires_z_image_provenance = record.backend == Backend::Candle
        && record.target.model_id == "z_image"
        && record.evidence_scope == EvidenceScope::Authoritative
        && record.status == RecordStatus::Complete;
    let is_authoritative_qwen_mlx = record.backend == Backend::Mlx
        && record.target.model_id == "qwen_image"
        && record.evidence_scope == EvidenceScope::Authoritative
        && matches!(
            record.status,
            RecordStatus::Complete | RecordStatus::RuntimeComplete
        );
    if record.source_provenance.is_some() && !is_authoritative_qwen_mlx {
        return Err(format!(
            "{} sourceProvenance is valid only for complete authoritative Qwen MLX evidence",
            record.id
        ));
    }
    let requires_qwen_mlx_provenance = is_authoritative_qwen_mlx
        && record.source_provenance == Some(SourceProvenance::PhysicalMlxV1);
    let requires_provenance = requires_z_image_provenance || requires_qwen_mlx_provenance;
    let requires_audio_derivation = record.quality.audio.is_some();
    if requires_qwen_mlx_provenance && record.artifact.inventory_sha256.is_none() {
        return Err(format!(
            "{} authoritative Qwen MLX evidence requires an exact artifact inventory",
            record.id
        ));
    }
    let Some(derivation) = &record.derivation else {
        return if requires_provenance {
            Err(format!("{} requires source-session derivation", record.id))
        } else if requires_audio_derivation {
            Err(format!(
                "{} typed audio quality requires physical source-session derivation",
                record.id
            ))
        } else {
            Ok(())
        };
    };
    require_nonempty(&derivation.justification, "record.derivation.justification")?;
    let dimensions = [
        (SourceClaim::Memory, &derivation.memory),
        (SourceClaim::Quality, &derivation.quality),
        (SourceClaim::NegativeMutation, &derivation.negative_mutation),
        (SourceClaim::Lifecycle, &derivation.lifecycle),
        (SourceClaim::Loadability, &derivation.loadability),
        (SourceClaim::Overlay, &derivation.overlay),
    ];
    let mut derivation_session_ids = BTreeSet::new();
    for (claim, reference) in dimensions {
        if reference.source_session_ids.is_empty() {
            return Err(format!("{} has an empty derivation source list", record.id));
        }
        let unique = reference.source_session_ids.iter().collect::<BTreeSet<_>>();
        if unique.len() != reference.source_session_ids.len() {
            return Err(format!("{} repeats a derivation source", record.id));
        }
        for id in &reference.source_session_ids {
            derivation_session_ids.insert(id.as_str());
            let session = sessions
                .get(id.as_str())
                .ok_or_else(|| format!("{} references missing source session {id}", record.id))?;
            if !session.claims.contains(&claim) {
                return Err(format!(
                    "{} source session {id} does not claim {claim:?}",
                    record.id
                ));
            }
            if requires_qwen_mlx_provenance && session.kind != SourceSessionKind::PhysicalMlx {
                return Err(format!(
                    "{} authoritative Qwen MLX derivation requires a physical_mlx source session",
                    record.id
                ));
            }
            if requires_provenance {
                validate_source_inputs_against_record(
                    record,
                    session,
                    claim,
                    inventory_inputs,
                    requires_qwen_mlx_provenance,
                )?;
            }
            // `ltx_2_5` EXACTLY, not the `ltx_` family: the axes this demands
            // (`transformerVariant`, `decoder`) are only *required* by `validate_record` for
            // `ltx_2_5`, so a family-wide gate here would make a future `ltx_2_3` record with a
            // physical derivation permanently unloadable — it could never satisfy axes the record
            // schema does not ask it to carry.
            if record.target.model_id == "ltx_2_5" {
                let target = session.target.as_ref().ok_or_else(|| {
                    format!(
                        "{} LTX derivation source {id} has no target identity",
                        record.id
                    )
                })?;
                let exact_identity = target.tier == record.target.tier
                    && target.mode == record.target.mode
                    && target.overlay == record.target.overlay
                    && target.rung == record.strategy.rung
                    && target.transformer_variant == record.target.transformer_variant
                    && target.decoder == record.target.decoder;
                if !exact_identity
                    || target.transformer_variant.is_none()
                    || target.decoder.is_none()
                    || record.target.transformer_variant.is_none()
                    || record.target.decoder.is_none()
                {
                    return Err(format!(
                        "{} source {id} does not exactly match the complete LTX pipeline identity",
                        record.id
                    ));
                }
            }
            if let Some(target) = &session.target {
                if matches!(
                    claim,
                    SourceClaim::Memory | SourceClaim::Quality | SourceClaim::Overlay
                ) && target.tier != record.target.tier
                {
                    return Err(format!(
                        "{} cannot derive {claim:?} across precision tiers from {id}",
                        record.id
                    ));
                }
                if claim == SourceClaim::Memory && target.rung != record.strategy.rung {
                    return Err(format!(
                        "{} cannot derive memory across rungs from {id}",
                        record.id
                    ));
                }
                if matches!(reference.kind, DerivationKind::Direct)
                    && matches!(claim, SourceClaim::Quality | SourceClaim::Overlay)
                    && target.overlay != record.target.overlay
                {
                    return Err(format!(
                        "{} direct {claim:?} source {id} has the wrong overlay",
                        record.id
                    ));
                }
            }
        }
    }
    if requires_provenance {
        let mut loadability_inputs = BTreeMap::<SourceInputRole, &SourceInput>::new();
        for id in &derivation.loadability.source_session_ids {
            let session = sessions
                .get(id.as_str())
                .ok_or_else(|| format!("{} references missing source session {id}", record.id))?;
            for input in &session.inputs {
                if let Some(existing) = loadability_inputs.insert(input.role, input) {
                    if existing != input {
                        return Err(format!(
                            "{} loadability sources disagree on exact {:?} input identity",
                            record.id, input.role
                        ));
                    }
                }
            }
        }
    }
    if requires_qwen_mlx_provenance && derivation_session_ids.len() != 1 {
        return Err(format!(
            "{} authoritative Qwen MLX claims must share one physical capture session",
            record.id
        ));
    }
    if requires_qwen_mlx_provenance {
        let session_id = derivation_session_ids
            .iter()
            .next()
            .expect("physical MLX derivation has exactly one session");
        let session = sessions
            .get(session_id)
            .expect("physical MLX derivation session was resolved above");
        validate_physical_mlx_outputs_against_record(record, session)?;
    }
    if record.quality.audio.is_some() {
        if derivation.quality.source_session_ids.len() != 1 {
            return Err(format!(
                "{} typed audio quality must bind exactly one physical A/V source session",
                record.id
            ));
        }
        let session_id = &derivation.quality.source_session_ids[0];
        let session = sessions.get(session_id.as_str()).ok_or_else(|| {
            format!(
                "{} references missing source session {session_id}",
                record.id
            )
        })?;
        if session.kind != SourceSessionKind::PhysicalMlx {
            return Err(format!(
                "{} typed audio quality source must be physical_mlx",
                record.id
            ));
        }
        validate_physical_mlx_outputs_against_record(record, session)?;
    }
    if record.target.model_id.starts_with("ltx_") {
        for session_id in derivation_session_ids {
            let session = sessions
                .get(session_id)
                .expect("all derivation sessions were resolved above");
            if session.kind == SourceSessionKind::PhysicalMlx {
                validate_physical_mlx_outputs_against_record(record, session)?;
            }
        }
    }
    if !matches!(
        derivation.memory.kind,
        DerivationKind::Direct | DerivationKind::ConservativeUpperBound
    ) {
        return Err(format!(
            "{} has an invalid memory derivation kind",
            record.id
        ));
    }
    if derivation.loadability.kind != DerivationKind::Direct {
        return Err(format!(
            "{} loadability must be directly sourced",
            record.id
        ));
    }
    Ok(())
}

fn validate_source_inputs_against_record(
    record: &EvidenceRecord,
    session: &SourceSession,
    claim: SourceClaim,
    inventory_inputs: &BTreeMap<(SourceInputRole, String), &SourceInput>,
    allow_physical_mlx_inventory: bool,
) -> Result<(), String> {
    let fingerprint = match &record.loadability.resolved_path_fingerprint {
        RequiredNullable::Value(value) => value.as_str(),
        RequiredNullable::Null => "",
    };
    for input in &session.inputs {
        let inventory_key = (input.role, input.variant.clone());
        if let Some(expected_input) = inventory_inputs.get(&inventory_key) {
            if **expected_input != *input {
                return Err(format!(
                    "{} source session {} input differs from its exact inventory identity",
                    record.id, session.id
                ));
            }
        } else if !allow_physical_mlx_inventory || session.kind != SourceSessionKind::PhysicalMlx {
            return Err(format!(
                "{} source session {} has no canonical {:?}/{} inventory",
                record.id, session.id, input.role, input.variant
            ));
        }
        if input.role == SourceInputRole::Base {
            if input.repository != record.artifact.repository
                || input.resolved_revision != record.artifact.resolved_revision
            {
                return Err(format!(
                    "{} source session {} base input does not match record artifact identity",
                    record.id, session.id
                ));
            }
            let expected_tier = session
                .target
                .as_ref()
                .map_or(record.target.tier.as_str(), |target| target.tier.as_str());
            if input.variant != expected_tier {
                return Err(format!(
                    "{} source session {} base input has the wrong tier variant",
                    record.id, session.id
                ));
            }
            if allow_physical_mlx_inventory
                && record.artifact.inventory_sha256.as_deref() != Some(input.sha256.as_str())
            {
                return Err(format!(
                    "{} source session {} base input does not match the record artifact inventory",
                    record.id, session.id
                ));
            }
        }

        let exact_overlay_source = session
            .target
            .as_ref()
            .is_none_or(|target| target.overlay == record.target.overlay)
            && matches!(
                claim,
                SourceClaim::Quality | SourceClaim::Loadability | SourceClaim::Overlay
            );
        if !exact_overlay_source {
            continue;
        }
        let token = match input.role {
            SourceInputRole::Base => format!(
                "{}@{}:{}",
                input.repository, input.resolved_revision, input.variant
            ),
            SourceInputRole::Control => {
                format!("+{}@{}", input.repository, input.resolved_revision)
            }
            SourceInputRole::Adapter => format!("+lora@{}", input.resolved_revision),
        };
        if !fingerprint.contains(&token) {
            return Err(format!(
                "{} source session {} input is absent from the record artifact fingerprint",
                record.id, session.id
            ));
        }
    }
    Ok(())
}

fn validate_record(record: &EvidenceRecord) -> Result<(), String> {
    validate_record_metadata(record, false)
}

fn validate_record_metadata(
    record: &EvidenceRecord,
    accounting_observation: bool,
) -> Result<(), String> {
    require_nonempty(&record.id, "record.id")?;
    require_nonempty(&record.logical_case_id, "record.logicalCaseId")?;
    if !has_prefixed_hex(&record.id, "imc-", 20) {
        return Err("record.id must be imc- plus 20 lowercase hex digits".to_owned());
    }
    if !has_prefixed_hex(&record.logical_case_id, "implan-", 20) {
        return Err(format!(
            "{} logicalCaseId must be implan- plus 20 lowercase hex digits",
            record.id
        ));
    }
    validate_git_state(&record.repositories.scene_works, true, &record.id)?;
    validate_git_state(&record.repositories.inference, false, &record.id)?;
    validate_hardware(&record.hardware, &record.id)?;
    if !matches!(
        (record.backend, &record.hardware),
        (Backend::Mlx, Hardware::Mlx(_)) | (Backend::Candle, Hardware::Cuda(_))
    ) {
        return Err(format!(
            "{} backend does not agree with its hardware contract arm",
            record.id
        ));
    }
    for (value, field) in [
        (&record.artifact.repository, "artifact.repository"),
        (
            &record.artifact.resolved_revision,
            "artifact.resolvedRevision",
        ),
        (&record.artifact.variant, "artifact.variant"),
        (&record.target.model_id, "target.modelId"),
        (&record.target.provider, "target.provider"),
        (&record.target.tier, "target.tier"),
        (&record.target.mode, "target.mode"),
        (&record.target.overlay, "target.overlay"),
        (&record.fixture, "fixture"),
        (&record.calibration_fingerprint, "calibrationFingerprint"),
        (&record.captured_at, "capturedAt"),
    ] {
        require_nonempty(value, &format!("{}.{}", record.id, field))?;
    }
    if !is_rfc3339_datetime(&record.captured_at) {
        return Err(format!("{} capturedAt is not RFC 3339", record.id));
    }
    if record.target.model_id == "ltx_2_5"
        && (record.target.transformer_variant.is_none() || record.target.decoder.is_none())
    {
        return Err(format!(
            "{} LTX-2.5 target must identify transformerVariant and decoder",
            record.id
        ));
    }
    if record
        .quality
        .contract
        .as_deref()
        .is_some_and(str::is_empty)
        || [
            record.quality.maximum_error,
            record.quality.mean_error,
            record.quality.root_mean_square_error,
            record.quality.maximum_error_threshold,
            record.quality.mean_error_threshold,
            record.quality.root_mean_square_error_threshold,
        ]
        .into_iter()
        .flatten()
        .any(|value| value < 0.0)
    {
        return Err(format!("{} quality fields violate the schema", record.id));
    }
    if let Some(audio) = &record.quality.audio {
        validate_audio_quality(audio, &record.id)?;
    }
    if record
        .artifact
        .inventory_sha256
        .as_deref()
        .is_some_and(|value| value.len() != 64 || !is_lower_hex(value))
    {
        return Err(format!("{} artifact inventorySha256 is invalid", record.id));
    }
    if let RequiredNullable::Value(mutation) = &record.negative_mutation {
        if [mutation.maximum_error, mutation.mean_error]
            .into_iter()
            .flatten()
            .any(|value| value < 0.0)
        {
            return Err(format!(
                "{} negativeMutation metrics must be nonnegative",
                record.id
            ));
        }
    }
    if [
        record.target.geometry.width,
        record.target.geometry.height,
        record.target.geometry.batch,
        record.target.geometry.frames,
    ]
    .contains(&0)
    {
        return Err(format!("{} target geometry must be positive", record.id));
    }
    let engaged = record
        .strategy
        .engaged_rungs
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let canonical = StrategyRung::ALL
        .into_iter()
        .filter(|rung| engaged.contains(rung))
        .collect::<Vec<_>>();
    if engaged.len() != record.strategy.engaged_rungs.len()
        || canonical != record.strategy.engaged_rungs
        || !engaged.contains(&StrategyRung::Resident)
        || !engaged.contains(&record.strategy.rung)
    {
        return Err(format!(
            "{} strategy.engagedRungs must be a unique canonical set containing resident and the selected rung",
            record.id
        ));
    }
    validate_sweep(&record.sweep, &record.id)?;
    if let Some(diagnostics) = &record.diagnostics {
        require_nonempty(
            &diagnostics.adapter,
            &format!("{}.diagnostics.adapter", record.id),
        )?;
        for blocker in &diagnostics.blockers {
            require_nonempty(blocker, &format!("{}.diagnostics.blockers", record.id))?;
        }
        for measurement in &diagnostics.measurements {
            require_nonempty(
                &measurement.name,
                &format!("{}.diagnostics.measurements.name", record.id),
            )?;
            require_nonempty(
                &measurement.unit,
                &format!("{}.diagnostics.measurements.unit", record.id),
            )?;
        }
    }

    match record.status {
        RecordStatus::Complete => validate_complete(record, accounting_observation),
        RecordStatus::RuntimeComplete => validate_runtime_complete(record, accounting_observation),
        RecordStatus::NegativeComplete => validate_negative_complete(record),
        RecordStatus::Gated => Ok(()),
    }
}

fn validate_runtime_complete(
    record: &EvidenceRecord,
    accounting_observation: bool,
) -> Result<(), String> {
    let identity = identity_runtime_resident_bytes(record).is_some();
    if record.target.overlay != "none" && !identity {
        return Err(format!(
            "{} runtime-complete evidence requires a plain route or proven native identity execution",
            record.id
        ));
    }
    if record.repositories.scene_works.dirty || record.repositories.inference.dirty {
        return Err(format!(
            "{} runtime-complete evidence has a dirty repository",
            record.id
        ));
    }
    let sole_case = record.sweep.cases.first();
    if !record.sweep.range_verified
        || record.sweep.cases.len() != 1
        || sole_case.is_none_or(|case| {
            case.result != SweepResult::Passed || case.parameters != record.strategy.parameters
        })
    {
        return Err(format!(
            "{} runtime-complete evidence needs exactly one passed case matching its strategy parameters",
            record.id
        ));
    }
    let predicted = required_value(
        &record.predicted_peak_bytes,
        &record.id,
        "predictedPeakBytes",
    )?;
    if let Some(predicted) = predicted.full() {
        if predicted.overall
            < predicted
                .conditioning
                .max(predicted.denoise)
                .max(predicted.decode)
        {
            return Err(format!(
                "{} predicted overall does not cover phase peaks",
                record.id
            ));
        }
    }
    if !accounting_observation {
        let observed = required_value(&record.observed_memory, &record.id, "observedMemory")?;
        if let Some(observed) = observed.full() {
            validate_phase_metrics(observed, &record.id)?;
        }
        if observed.overall_non_reclaimable_bytes() > record.hardware.memory_bytes() {
            return Err(format!(
                "{} observed resident memory exceeds hardware",
                record.id
            ));
        }
        // The wired ceiling was checked only on `complete` before sc-18864, which is exactly how three
        // runtime-complete `mlx:flux2_dev` records shipped asserting up to 26.0 GB more wired residency
        // than the probed limit. Both statuses now carry the check, against the non-reclaimable figure.
        if let (Hardware::Mlx(hardware), Some(observed)) = (&record.hardware, observed.full()) {
            if observed.overall.non_reclaimable_bytes() > hardware.wired_limit_bytes {
                return Err(format!(
                    "{} observed wired memory exceeds hardware",
                    record.id
                ));
            }
        }
    }
    let scenarios: BTreeMap<_, _> = record
        .scenarios
        .iter()
        .map(|scenario| (scenario.name, scenario))
        .collect();
    let required = [
        ScenarioName::ExactFit,
        ScenarioName::UnknownBudget,
        ScenarioName::StaleEvidence,
        ScenarioName::WarmRepeat,
        ScenarioName::Cancel,
        ScenarioName::Error,
        ScenarioName::Loadability,
        ScenarioName::Overlay,
    ];
    if record.scenarios.len() != required.len() || scenarios.len() != required.len() {
        return Err(format!(
            "{} runtime-complete scenarios must be unique and exhaustive",
            record.id
        ));
    }
    for name in [
        ScenarioName::ExactFit,
        ScenarioName::UnknownBudget,
        ScenarioName::StaleEvidence,
        ScenarioName::Loadability,
    ] {
        if scenarios.get(&name).map(|scenario| scenario.result) != Some(ScenarioResult::Passed) {
            return Err(format!("{} scenario {name:?} must pass", record.id));
        }
    }
    let warm_repeat = scenarios
        .get(&ScenarioName::WarmRepeat)
        .ok_or_else(|| format!("{} is missing scenario WarmRepeat", record.id))?;
    let cancel = scenarios
        .get(&ScenarioName::Cancel)
        .ok_or_else(|| format!("{} is missing scenario Cancel", record.id))?;
    let error = scenarios
        .get(&ScenarioName::Error)
        .ok_or_else(|| format!("{} is missing scenario Error", record.id))?;
    let lifecycle_not_run = [warm_repeat, cancel, error]
        .iter()
        .all(|scenario| scenario.result == ScenarioResult::NotRun);
    let parity_only_lifecycle = warm_repeat.result == ScenarioResult::Passed
        && cancel.result == ScenarioResult::NotRun
        && error.result == ScenarioResult::NotRun;
    let lifecycle_passed = [warm_repeat, cancel, error]
        .iter()
        .all(|scenario| scenario.result == ScenarioResult::Passed)
        && [cancel, error].iter().all(|scenario| {
            scenario.cleanup_verified == Some(true) && scenario.warm_follow_up_passed == Some(true)
        });
    if !lifecycle_not_run && !parity_only_lifecycle && !lifecycle_passed {
        return Err(format!(
            "{} runtime lifecycle must be entirely not_run, parity-only, or fully passed with cleanup and recovery",
            record.id
        ));
    }
    for (name, scenario) in [
        (ScenarioName::WarmRepeat, warm_repeat),
        (ScenarioName::Cancel, cancel),
        (ScenarioName::Error, error),
    ] {
        if scenario.reason.as_deref().is_none_or(str::is_empty) {
            return Err(format!("{} scenario {name:?} requires a reason", record.id));
        }
    }
    let exact = scenarios[&ScenarioName::ExactFit];
    if exact.predicted_bytes.is_none() || exact.predicted_bytes != exact.effective_budget_bytes {
        return Err(format!(
            "{} exact_fit must exercise predicted == effective budget",
            record.id
        ));
    }
    let overlay = scenarios[&ScenarioName::Overlay];
    let expected_overlay = if identity {
        ScenarioResult::Passed
    } else {
        ScenarioResult::NotApplicable
    };
    if overlay.result != expected_overlay || overlay.reason.as_deref().is_none_or(str::is_empty) {
        return Err(format!(
            "{} runtime-complete evidence requires the matching overlay scenario",
            record.id
        ));
    }
    if !matches!(record.negative_mutation, RequiredNullable::Null) {
        return Err(format!(
            "{} unexecuted negative mutation must remain null",
            record.id
        ));
    }
    let quality = &record.quality;
    // sc-22738: a receipt declaring `warmPasses: 0` ran no comparison render, so its quality is
    // `not_run` by construction and carries no figure to check — the thresholds it WOULD have been
    // judged by still travel. Degrades to "not measured"; never a refusal, never a synthetic 0.
    if quality.warm_passes == Some(0) {
        if quality.result != Some(QualityResult::NotRun) {
            return Err(format!(
                "{} declares quality.warmPasses 0, so its quality must be not_run",
                record.id
            ));
        }
        if quality.maximum_error.is_some()
            || quality.mean_error.is_some()
            || quality.root_mean_square_error.is_some()
            || quality.audio.is_some()
        {
            return Err(format!(
                "{} declares quality.warmPasses 0 but carries a comparison figure it cannot have \
                 measured",
                record.id
            ));
        }
        require_quality_thresholds(quality, &record.id)?;
        return require_runtime_complete_loadability(record);
    }
    if quality.identical_inputs != Some(true) || quality.result != Some(QualityResult::Passed) {
        return Err(format!(
            "{} runtime-complete quality evidence did not pass",
            record.id
        ));
    }
    let (maximum_error, mean_error, maximum_threshold, mean_threshold) =
        require_complete_quality_fields(quality, &record.id)?;
    if maximum_error > maximum_threshold || mean_error > mean_threshold {
        return Err(format!("{} quality thresholds were exceeded", record.id));
    }
    let rmse = quality
        .root_mean_square_error
        .ok_or_else(|| format!("{} is missing quality.rootMeanSquareError", record.id))?;
    let rmse_threshold = quality.root_mean_square_error_threshold.ok_or_else(|| {
        format!(
            "{} is missing quality.rootMeanSquareErrorThreshold",
            record.id
        )
    })?;
    if rmse > rmse_threshold {
        return Err(format!("{} RMSE threshold was exceeded", record.id));
    }
    require_runtime_complete_loadability(record)
}

fn require_runtime_complete_loadability(record: &EvidenceRecord) -> Result<(), String> {
    if record.loadability.result != LoadabilityResult::Passed
        || !matches!(
            &record.loadability.resolved_path_fingerprint,
            RequiredNullable::Value(value) if !value.is_empty()
        )
    {
        return Err(format!(
            "{} runtime-complete loadability did not pass",
            record.id
        ));
    }
    Ok(())
}

fn validate_git_state(state: &GitState, require_matrix: bool, id: &str) -> Result<(), String> {
    if !(7..=40).contains(&state.revision.len()) || !is_lower_hex(&state.revision) {
        return Err(format!("{id} has an invalid repository revision"));
    }
    if require_matrix {
        let revision = state
            .matrix_source_revision
            .as_deref()
            .ok_or_else(|| format!("{id} is missing sceneWorks.matrixSourceRevision"))?;
        let suffix = revision
            .strip_prefix("source-tree:")
            .ok_or_else(|| format!("{id} has an invalid matrixSourceRevision"))?;
        if suffix.is_empty() || !is_lower_hex(suffix) {
            return Err(format!("{id} has an invalid matrixSourceRevision"));
        }
    }
    Ok(())
}

fn validate_hardware(hardware: &Hardware, id: &str) -> Result<(), String> {
    match hardware {
        Hardware::Cuda(hardware) => {
            if hardware.memory_bytes == 0 {
                return Err(format!("{id} hardware.memoryBytes must be positive"));
            }
            for value in [
                &hardware.probe,
                &hardware.device_id,
                &hardware.name,
                &hardware.compute_capability,
                &hardware.driver_version,
                &hardware.runtime_version,
            ] {
                require_nonempty(value, &format!("{id}.hardware"))?;
            }
        }
        Hardware::Mlx(hardware) => {
            if hardware.memory_bytes == 0
                || hardware.mlx_memory_limit_bytes == 0
                || hardware.wired_limit_bytes == 0
            {
                return Err(format!("{id} MLX hardware limits must be positive"));
            }
            for value in [
                &hardware.probe,
                &hardware.model,
                &hardware.chip,
                &hardware.os_version,
                &hardware.metal_device,
            ] {
                require_nonempty(value, &format!("{id}.hardware"))?;
            }
        }
    }
    Ok(())
}

fn validate_sweep(sweep: &Sweep, id: &str) -> Result<(), String> {
    if sweep.cases.is_empty() {
        return Err(format!("{id} sweep cases must be nonempty"));
    }
    let mut names = BTreeSet::new();
    for axis in &sweep.axes {
        require_nonempty(&axis.parameter, &format!("{id}.sweep.axis.parameter"))?;
        if axis.tested_values.is_empty()
            || axis
                .tested_values
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .len()
                != axis.tested_values.len()
            || !names.insert(&axis.parameter)
        {
            return Err(format!("{id} sweep axes and tested values must be unique"));
        }
    }
    for (index, case) in sweep.cases.iter().enumerate() {
        if sweep.cases[..index]
            .iter()
            .any(|prior| prior.parameters == case.parameters)
        {
            return Err(format!("{id} sweep cases must be unique"));
        }
    }
    Ok(())
}

fn validate_complete(record: &EvidenceRecord, accounting_observation: bool) -> Result<(), String> {
    if record.repositories.scene_works.dirty || record.repositories.inference.dirty {
        return Err(format!(
            "{} complete evidence has a dirty repository",
            record.id
        ));
    }
    if !record.sweep.range_verified {
        return Err(format!(
            "{} complete sweep is not range-verified",
            record.id
        ));
    }
    if !record.sweep.cases.iter().any(|case| {
        case.result == SweepResult::Passed && case.parameters == record.strategy.parameters
    }) {
        return Err(format!(
            "{} exact strategy parameters are not a passed sweep case",
            record.id
        ));
    }
    for axis in &record.sweep.axes {
        let actual = record
            .sweep
            .cases
            .iter()
            .filter(|case| case.result == SweepResult::Passed)
            .map(|case| {
                case.parameters
                    .get(&axis.parameter)
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        format!(
                            "{} passed sweep case lacks integer axis {}",
                            record.id, axis.parameter
                        )
                    })
            })
            .collect::<Result<BTreeSet<_>, _>>()?;
        let declared = axis.tested_values.iter().copied().collect::<BTreeSet<_>>();
        if actual.is_empty() || actual != declared {
            return Err(format!(
                "{} axis {} is not derived from passed sweep cases",
                record.id, axis.parameter
            ));
        }
    }
    let predicted = required_value(
        &record.predicted_peak_bytes,
        &record.id,
        "predictedPeakBytes",
    )?;
    let predicted = predicted.full().ok_or_else(|| {
        format!(
            "{} complete evidence requires full predicted phase telemetry",
            record.id
        )
    })?;
    if predicted.overall
        < predicted
            .conditioning
            .max(predicted.denoise)
            .max(predicted.decode)
    {
        return Err(format!(
            "{} predicted overall does not cover phase peaks",
            record.id
        ));
    }
    if !accounting_observation {
        let observed = required_value(&record.observed_memory, &record.id, "observedMemory")?;
        let observed = observed.full().ok_or_else(|| {
            format!(
                "{} complete evidence requires full observed phase telemetry",
                record.id
            )
        })?;
        validate_phase_metrics(observed, &record.id)?;
        if observed.overall.non_reclaimable_bytes() > record.hardware.memory_bytes() {
            return Err(format!(
                "{} observed resident memory exceeds hardware",
                record.id
            ));
        }
        if let Hardware::Mlx(hardware) = &record.hardware {
            if observed.overall.non_reclaimable_bytes() > hardware.wired_limit_bytes {
                return Err(format!(
                    "{} observed wired memory exceeds hardware",
                    record.id
                ));
            }
        }
    }
    let scenarios: BTreeMap<_, _> = record
        .scenarios
        .iter()
        .map(|scenario| (scenario.name, scenario))
        .collect();
    let required = [
        ScenarioName::ExactFit,
        ScenarioName::UnknownBudget,
        ScenarioName::StaleEvidence,
        ScenarioName::WarmRepeat,
        ScenarioName::Cancel,
        ScenarioName::Error,
        ScenarioName::Loadability,
        ScenarioName::Overlay,
    ];
    if record.scenarios.len() != required.len() || scenarios.len() != required.len() {
        return Err(format!(
            "{} complete scenarios must be unique and exhaustive",
            record.id
        ));
    }
    for name in required {
        let scenario = scenarios
            .get(&name)
            .ok_or_else(|| format!("{} is missing scenario {name:?}", record.id))?;
        let valid = if name == ScenarioName::Overlay {
            matches!(
                scenario.result,
                ScenarioResult::Passed | ScenarioResult::NotApplicable
            )
        } else {
            scenario.result == ScenarioResult::Passed
        };
        if !valid {
            return Err(format!("{} scenario {name:?} did not pass", record.id));
        }
    }
    for name in [ScenarioName::Cancel, ScenarioName::Error] {
        let scenario = scenarios[&name];
        if scenario.cleanup_verified != Some(true) || scenario.warm_follow_up_passed != Some(true) {
            return Err(format!(
                "{} scenario {name:?} lacks cleanup proof",
                record.id
            ));
        }
    }
    let exact = scenarios[&ScenarioName::ExactFit];
    if exact.predicted_bytes.is_none() || exact.predicted_bytes != exact.effective_budget_bytes {
        return Err(format!(
            "{} exact_fit must exercise predicted == effective budget",
            record.id
        ));
    }
    if scenarios[&ScenarioName::Overlay].result == ScenarioResult::NotApplicable
        && scenarios[&ScenarioName::Overlay]
            .reason
            .as_deref()
            .is_none_or(str::is_empty)
    {
        return Err(format!(
            "{} overlay not_applicable requires a reason",
            record.id
        ));
    }

    let quality = &record.quality;
    if (quality.identical_inputs != Some(true) && quality.identical_latents != Some(true))
        || quality.result != Some(QualityResult::Passed)
    {
        return Err(format!(
            "{} complete quality evidence did not pass",
            record.id
        ));
    }
    let (maximum_error, mean_error, maximum_threshold, mean_threshold) =
        require_complete_quality_fields(quality, &record.id)?;
    if maximum_error > maximum_threshold || mean_error > mean_threshold {
        return Err(format!("{} quality thresholds were exceeded", record.id));
    }
    let mutation = required_value(&record.negative_mutation, &record.id, "negativeMutation")?;
    if mutation.measured != Some(true)
        || mutation.result != Some(NegativeMutationResult::FailedAsExpected)
        || mutation.parameters.is_none()
        || mutation.maximum_error.is_none()
        || mutation.mean_error.is_none()
    {
        return Err(format!(
            "{} complete negative mutation is incomplete",
            record.id
        ));
    }
    if mutation
        .maximum_error
        .is_some_and(|value| value <= maximum_threshold)
        && mutation
            .mean_error
            .is_some_and(|value| value <= mean_threshold)
    {
        return Err(format!(
            "{} negative mutation did not breach a quality threshold",
            record.id
        ));
    }
    if record.loadability.result != LoadabilityResult::Passed
        || !matches!(
            &record.loadability.resolved_path_fingerprint,
            RequiredNullable::Value(value) if !value.is_empty()
        )
    {
        return Err(format!("{} complete loadability did not pass", record.id));
    }
    Ok(())
}

fn validate_negative_complete(record: &EvidenceRecord) -> Result<(), String> {
    let (maximum_threshold, mean_threshold) =
        require_quality_thresholds(&record.quality, &record.id)?;
    let mutation = required_value(&record.negative_mutation, &record.id, "negativeMutation")?;
    if mutation.measured != Some(true)
        || mutation.result != Some(NegativeMutationResult::FailedAsExpected)
        || mutation.parameters.is_none()
        || mutation.maximum_error.is_none()
        || mutation.mean_error.is_none()
    {
        return Err(format!(
            "{} negative_complete mutation is incomplete",
            record.id
        ));
    }
    if mutation.parameters.as_ref() != Some(&record.strategy.parameters) {
        return Err(format!(
            "{} negative_complete parameters do not match its strategy",
            record.id
        ));
    }
    if mutation
        .maximum_error
        .is_some_and(|value| value <= maximum_threshold)
        && mutation
            .mean_error
            .is_some_and(|value| value <= mean_threshold)
    {
        return Err(format!(
            "{} negative_complete did not breach a quality threshold",
            record.id
        ));
    }
    Ok(())
}

fn require_quality_thresholds(quality: &Quality, id: &str) -> Result<(f64, f64), String> {
    match (
        quality.maximum_error_threshold,
        quality.mean_error_threshold,
    ) {
        (Some(maximum_threshold), Some(mean_threshold))
            if quality
                .contract
                .as_deref()
                .is_some_and(|value| !value.is_empty()) =>
        {
            Ok((maximum_threshold, mean_threshold))
        }
        _ => Err(format!("{id} quality threshold evidence is incomplete")),
    }
}

fn require_complete_quality_fields(
    quality: &Quality,
    id: &str,
) -> Result<(f64, f64, f64, f64), String> {
    let (maximum_threshold, mean_threshold) = require_quality_thresholds(quality, id)?;
    match (quality.maximum_error, quality.mean_error) {
        (Some(maximum), Some(mean)) => Ok((maximum, mean, maximum_threshold, mean_threshold)),
        _ => Err(format!("{id} complete quality measurements are incomplete")),
    }
}

fn validate_phase_metrics(metrics: &PhaseMetrics, id: &str) -> Result<(), String> {
    let phases = [&metrics.conditioning, &metrics.denoise, &metrics.decode];
    // `allocatorBytes` is DERIVED, so this is an identity, not an ordering. Before sc-18864 the
    // rule was `allocator >= active`, which let three names carry one number and let the derived
    // bound drift from its own definition.
    for phase in phases.into_iter().chain([&metrics.overall]) {
        if phase.allocator_bytes != phase.active_bytes.saturating_add(phase.reclaimable_bytes) {
            return Err(format!("{id} phase metrics are internally inconsistent"));
        }
    }
    for (overall, maximum) in [
        (
            metrics.overall.active_bytes,
            phases
                .iter()
                .map(|phase| phase.active_bytes)
                .max()
                .unwrap_or(0),
        ),
        (
            metrics.overall.allocator_bytes,
            phases
                .iter()
                .map(|phase| phase.allocator_bytes)
                .max()
                .unwrap_or(0),
        ),
        (
            metrics.overall.reclaimable_bytes,
            phases
                .iter()
                .map(|phase| phase.reclaimable_bytes)
                .max()
                .unwrap_or(0),
        ),
    ] {
        if overall < maximum {
            return Err(format!(
                "{id} overall phase metrics do not cover phase peaks"
            ));
        }
    }
    Ok(())
}

fn required_value<'a, T>(
    value: &'a RequiredNullable<T>,
    id: &str,
    field: &str,
) -> Result<&'a T, String> {
    match value {
        RequiredNullable::Value(value) => Ok(value),
        RequiredNullable::Null => Err(format!("{id} complete {field} cannot be null")),
    }
}

fn require_nonempty(value: &str, field: &str) -> Result<(), String> {
    if value.is_empty() {
        Err(format!("{field} must be nonempty"))
    } else {
        Ok(())
    }
}

fn has_prefixed_hex(value: &str, prefix: &str, digits: usize) -> bool {
    value
        .strip_prefix(prefix)
        .is_some_and(|suffix| suffix.len() == digits && is_lower_hex(suffix))
}

fn is_lower_hex(value: &str) -> bool {
    value
        .bytes()
        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && is_lower_hex(value)
}

fn is_rfc3339_datetime(value: &str) -> bool {
    let Some((date, time_and_offset)) = value.split_once('T') else {
        return false;
    };
    let mut date_fields = date.split('-');
    let (Some(year), Some(month), Some(day), None) = (
        date_fields.next(),
        date_fields.next(),
        date_fields.next(),
        date_fields.next(),
    ) else {
        return false;
    };
    let (Ok(year), Ok(month), Ok(day)) = (
        year.parse::<i32>(),
        month.parse::<u32>(),
        day.parse::<u32>(),
    ) else {
        return false;
    };
    if date.len() != 10 || !(1..=12).contains(&month) {
        return false;
    }
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let max_day = match month {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    if !(1..=max_day).contains(&day) {
        return false;
    }

    let (time, valid_offset) = if let Some(time) = time_and_offset.strip_suffix('Z') {
        (time, true)
    } else {
        let Some(offset_index) = time_and_offset
            .char_indices()
            .skip(1)
            .find_map(|(index, character)| matches!(character, '+' | '-').then_some(index))
        else {
            return false;
        };
        let (time, offset) = time_and_offset.split_at(offset_index);
        let valid = offset.len() == 6
            && offset.as_bytes()[3] == b':'
            && offset[1..3].parse::<u32>().is_ok_and(|hours| hours <= 23)
            && offset[4..6]
                .parse::<u32>()
                .is_ok_and(|minutes| minutes <= 59);
        (time, valid)
    };
    if !valid_offset {
        return false;
    }
    let (clock, fraction_valid) = match time.split_once('.') {
        Some((clock, fraction)) => (
            clock,
            !fraction.is_empty() && fraction.bytes().all(|byte| byte.is_ascii_digit()),
        ),
        None => (time, true),
    };
    if !fraction_valid || clock.len() != 8 {
        return false;
    }
    let mut clock_fields = clock.split(':');
    let (Some(hour), Some(minute), Some(second), None) = (
        clock_fields.next(),
        clock_fields.next(),
        clock_fields.next(),
        clock_fields.next(),
    ) else {
        return false;
    };
    matches!(
        (
            hour.parse::<u32>(),
            minute.parse::<u32>(),
            second.parse::<u32>()
        ),
        (Ok(0..=23), Ok(0..=59), Ok(0..=59))
    )
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use serde_json::{json, Map, Value};

    use super::{
        load_bundle, load_packaged_bundle, validate_physical_mlx_outputs_against_record, Backend,
        BundleLoadError, CalibrationBinding, EvidenceBundle, EvidenceMismatchReason, EvidenceQuery,
        EvidenceRecord, EvidenceVerdict, Geometry, LoadShapeKey, Ltx25Decoder,
        Ltx25TransformerVariant, MlxAdmissionEnvelope, ObservedMemory, PredictedPeakBytes,
        RecordStatus, RequiredNullable, SourceSession, SourceSessionKind, StrategyRung,
        MEMORY_CALIBRATION_ABI, MEMORY_CALIBRATION_SCHEMA_VERSION,
        PACKAGED_MEMORY_CALIBRATION_EVIDENCE,
    };

    fn phase(value: u64) -> Value {
        json!({
            "activeBytes": value,
            "allocatorBytes": value + 10,
            "reclaimableBytes": 10
        })
    }

    fn complete_record() -> Value {
        json!({
            "id": "imc-aaaaaaaaaaaaaaaaaaaa",
            "logicalCaseId": "implan-bbbbbbbbbbbbbbbbbbbb",
            "status": "complete",
            "evidenceScope": "authoritative",
            "backend": "candle",
            "repositories": {
                "sceneWorks": {
                    "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "dirty": false,
                    "matrixSourceRevision": "source-tree:1111111"
                },
                "inference": {
                    "revision": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                    "dirty": false,
                    "closureDigest": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
                }
            },
            "hardware": {
                "probe": "nvidia-smi",
                "memoryBytes": 50000,
                "deviceId": "0",
                "name": "Fixture CUDA",
                "computeCapability": "9.0",
                "driverVersion": "999.1",
                "runtimeVersion": "12.8"
            },
            "artifact": {
                "repository": "SceneWorks/fixture",
                "resolvedRevision": "cccccccccccccccccccccccccccccccccccccccc",
                "variant": "q4"
            },
            "target": {
                "modelId": "fixture_model",
                "provider": "fixture_provider",
                "tier": "q4",
                "mode": "text_to_image",
                "overlay": "none",
                "geometry": { "width": 1024, "height": 1024, "batch": 1, "frames": 1 }
            },
            "fixture": "fixture-seed42",
            "strategy": {
                "rung": "bounded_decode",
                "engagedRungs": ["resident", "bounded_decode"],
                "parameters": { "decodeTileEdge": 512, "decodeOverlap": 128 }
            },
            "loadShape": "eager_materialization",
            "sweep": {
                "axes": [{ "parameter": "decodeTileEdge", "testedValues": [384, 512] }],
                "cases": [
                    {
                        "parameters": { "decodeTileEdge": 384, "decodeOverlap": 128 },
                        "result": "passed"
                    },
                    {
                        "parameters": { "decodeTileEdge": 512, "decodeOverlap": 128 },
                        "result": "passed"
                    },
                    {
                        "parameters": { "decodeTileEdge": 256, "decodeOverlap": 32 },
                        "result": "failed"
                    }
                ],
                "rangeVerified": true
            },
            "scenarios": [
                {
                    "name": "exact_fit", "result": "passed",
                    "predictedBytes": 200, "effectiveBudgetBytes": 200
                },
                { "name": "unknown_budget", "result": "passed" },
                { "name": "stale_evidence", "result": "passed" },
                { "name": "warm_repeat", "result": "passed" },
                {
                    "name": "cancel", "result": "passed",
                    "cleanupVerified": true, "warmFollowUpPassed": true
                },
                {
                    "name": "error", "result": "passed",
                    "cleanupVerified": true, "warmFollowUpPassed": true
                },
                { "name": "loadability", "result": "passed" },
                { "name": "overlay", "result": "not_applicable", "reason": "no overlay" }
            ],
            "predictedPeakBytes": {
                "conditioning": 100, "denoise": 200, "decode": 150, "overall": 200
            },
            "observedMemory": {
                "conditioning": phase(100),
                "denoise": phase(200),
                "decode": phase(150),
                "overall": phase(200)
            },
            "quality": {
                "contract": "tolerance",
                "identicalLatents": true,
                "result": "passed",
                "maximumError": 0.01,
                "meanError": 0.001,
                "maximumErrorThreshold": 0.08,
                "meanErrorThreshold": 0.01
            },
            "negativeMutation": {
                "parameters": { "decodeTileEdge": 256, "decodeOverlap": 32 },
                "measured": true,
                "result": "failed_as_expected",
                "maximumError": 0.09,
                "meanError": 0.02
            },
            "loadability": {
                "result": "passed",
                "resolvedPathFingerprint": "fixture@resolved:q4"
            },
            "diagnostics": {
                "adapter": "fixture",
                "execution": "executed",
                "blockers": [],
                "measurements": [{ "name": "peak", "unit": "bytes", "value": 200 }]
            },
            "calibrationFingerprint": "fixture-formula-v2",
            "capturedAt": "2026-07-28T12:00:00Z",
            "harnessVersion": "sceneworks-memory-v5"
        })
    }

    fn bundle(record: Value) -> String {
        json!({
            "schemaVersion": MEMORY_CALIBRATION_SCHEMA_VERSION,
            "harnessVersion": "sceneworks-memory-v5",
            "records": [record]
        })
        .to_string()
    }

    fn loaded_bundle() -> EvidenceBundle {
        load_bundle(&bundle(complete_record())).expect("valid fixture")
    }

    // Declared synthetic CPU protocol transformation, never measured calibration evidence.
    fn accounting_record(mut record: Value) -> Value {
        record["id"] = json!("imc-cccccccccccccccccccc");
        record["target"]["modelId"] = json!("flux3_klein_base");
        record["target"]["provider"] = json!("flux3_klein_base");
        record["backend"] = json!("candle");
        record.as_object_mut().unwrap().remove("observedMemory");
        record["measurementKind"] = json!("windows-owned-process-accounting-v1");
        record["diagnostics"]["measurements"] = json!([]);
        let phase = |first, last| {
            json!({ "dedicatedPeakBytes": 80, "sharedPeakBytes": 30,
            "totalCommittedPeakBytes": 100_000, "samples": 2, "firstSampleMs": first,
            "lastSampleMs": last, "maxGapMs": last-first })
        };
        record["ownedProcessMemory"] = json!({
            "schemaVersion": 1, "kind": "flux3_owned_process_memory_accounting_v1",
            "source": "Windows GPU Process Memory performance counters",
            "semantics": "sampled per-process dedicated/shared/total-committed accounting; not physical residency or CUDA active/reserved allocator bytes",
            "attribution": "own PID/start-time/executable and CUDA adapter LUID; includes any cross-process-shared allocations charged to this process",
            "physicalResidencyClaim": false, "allocatorActivityClaim": false,
            "deviceTotalDeltaAttributionClaim": false, "exclusiveThroughputClaim": false,
            "sampling": { "intervalMs": 200, "maxAllowedGapMs": 1500, "maxAllowedReadSkewMs": 250, "maxObservedReadSkewMs": 5, "losslessPeakClaim": false },
            "identity": { "pid": 42, "startedAt": "2026-10-23T00:00:00.0000000Z", "executable": "SYNTHETIC_CPU_ONLY",
                "luid": "0x00000000_0x00020806", "physicalGpuId": "0", "gpuUuid": "GPU-00000000-0000-0000-0000-000000000001", "pciBusId": "00000000:21:00.0", "logicalCudaOrdinal": 0 },
            "physicalNodes": [0,1], "phases": { "load": phase(0,200), "conditioning": phase(200,400), "denoise": phase(400,600), "decode": phase(600,800) },
            "overall": { "dedicatedPeakBytes": 80, "sharedPeakBytes": 30, "totalCommittedPeakBytes": 100_000,
                "samples": 5, "firstSampleMs": 0, "lastSampleMs": 800, "maxGapMs": 200 },
            "unavailableMetrics": { "physicalResidentBytes": null, "activeBytes": null, "allocatorBytes": null }
        });
        record["observedExecutionRecipe"] = json!({ "schemaVersion": 1, "backend": "candle", "provider": "flux3_klein_base",
            "tier": record["target"]["tier"], "actualLoadSpecSha256": "a".repeat(64),
            "actualGenerationRequestSha256": "b".repeat(64), "invocationRequestSha256": "c".repeat(64),
            "measuredStrategySha256": crate::memory_anchor::accounting_digest("flux3_observed_memory_strategy_v1\0", &record["strategy"]) });
        record["observedExecutionRecipeSha256"] = json!(crate::memory_anchor::accounting_digest(
            "flux3_observed_execution_recipe_v1\0",
            &record["observedExecutionRecipe"]
        ));
        record["observedOperatingConditions"] = json!({ "schemaVersion": 1, "sharingMode": "bounded-shared", "physicalGpuId": "0",
            "gpuUuid": "GPU-00000000-0000-0000-0000-000000000001", "pciBusId": "00000000:21:00.0", "observedAt": "2026-10-23T00:00:00.000Z",
            "totalDeviceBytes": 50000, "freeDeviceBytes": 40000, "foreignDedicatedBytes": 10, "foreignProcessCount": 1, "foreignMaxProcessBytes": 10,
            "foreignProcessLimitBytes": 1073741824_u64, "foreignTotalLimitBytes": 3221225472_u64,
            "observationScope": "producer-reservation-admission", "fitAuthorization": false, "exclusiveThroughputClaim": false, "physicalResidencyClaim": false });
        record
    }

    #[test]
    fn mixed_bundle_preserves_legacy_fit_and_keeps_accounting_non_fit() {
        let typed = accounting_record(complete_record());
        let mixed = json!({ "schemaVersion": MEMORY_CALIBRATION_SCHEMA_VERSION,
            "harnessVersion": "sceneworks-memory-v5", "records": [complete_record(), typed] });
        let loaded = load_bundle(&mixed.to_string()).expect("mixed strict typed bundle");
        assert_eq!(loaded.records.len(), 1);
        assert_eq!(loaded.observed_accounting_records.len(), 1);
        assert!(matches!(
            loaded.evidence_for(&exact_query()),
            EvidenceVerdict::Verified(_)
        ));
        let mut typed_query = exact_query();
        typed_query.model_id = "flux3_klein_base".into();
        typed_query.provider = "flux3_klein_base".into();
        assert_eq!(loaded.evidence_for(&typed_query), EvidenceVerdict::Unknown);
        let observation = &loaded.observed_accounting_records[0];
        assert_eq!(observation.target().model_id, "flux3_klein_base");
        assert_eq!(observation.id(), "imc-cccccccccccccccccccc");
        assert_eq!(
            observation.accounting.overall.total_committed_peak_bytes,
            100_000
        );
    }

    #[test]
    fn accounting_bundle_keeps_strict_metadata_completion_and_typed_obligations() {
        let valid = accounting_record(complete_record());
        for mutate in [
            |value: &mut Value| value["observedMemory"] = json!(null),
            |value: &mut Value| value["surpriseField"] = json!(true),
            |value: &mut Value| {
                value.as_object_mut().unwrap().remove("quality");
            },
            |value: &mut Value| value["quality"]["result"] = json!("failed"),
            |value: &mut Value| value["sweep"]["rangeVerified"] = json!(false),
            |value: &mut Value| value["scenarios"][4]["cleanupVerified"] = json!(false),
            |value: &mut Value| value["repositories"]["sceneWorks"]["dirty"] = json!(true),
            |value: &mut Value| value["measurementKind"] = json!("other"),
            |value: &mut Value| value["ownedProcessMemory"]["identity"]["pid"] = json!(0),
            |value: &mut Value| {
                value["ownedProcessMemory"]["sampling"]["maxObservedReadSkewMs"] = json!(251)
            },
            |value: &mut Value| {
                value["observedExecutionRecipe"]["actualLoadSpecSha256"] = json!("f".repeat(64))
            },
            |value: &mut Value| {
                value["observedOperatingConditions"]["fitAuthorization"] = json!(true)
            },
            |value: &mut Value| {
                value["diagnostics"]["measurements"] =
                    json!([{ "name": "denoiseDevicePeakDelta", "unit": "bytes", "value": 80 }])
            },
        ] {
            let mut mutant = valid.clone();
            mutate(&mut mutant);
            assert!(
                load_bundle(&bundle(mutant.clone())).is_err(),
                "accepted mutant {mutant}"
            );
        }
        // A runtime observation still satisfies runtime completion's exact-case obligations.
        let mut raw: Value = serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE).unwrap();
        let runtime = raw["records"]
            .as_array_mut()
            .unwrap()
            .iter()
            .find(|record| record["status"] == "runtime_complete" && record["backend"] == "candle")
            .unwrap()
            .clone();
        let runtime = accounting_record(runtime);
        let loaded = load_bundle(&bundle(runtime)).expect("typed runtime accounting completion");
        assert!(loaded.records.is_empty());
        assert_eq!(loaded.observed_accounting_records.len(), 1);
    }

    #[test]
    fn physical_mlx_source_sessions_load_and_bind_authoritative_qwen_inventory() {
        let mut record = mlx_record(
            128 * 1024 * 1024 * 1024,
            120 * 1024 * 1024 * 1024,
            96 * 1024 * 1024 * 1024,
        );
        record["target"]["modelId"] = json!("qwen_image");
        record["target"]["provider"] = json!("qwen_image");
        record["sourceProvenance"] = json!("physical_mlx_v1");
        record["artifact"]["inventorySha256"] = json!("d".repeat(64));
        record["loadability"]["resolvedPathFingerprint"] =
            json!(format!("SceneWorks/fixture@{}:q4", "c".repeat(40)));
        let session_id = format!("ims-{}", "1".repeat(20));
        let logical_case_id = record["logicalCaseId"]
            .as_str()
            .expect("fixture logical case id")
            .to_owned();
        let direct = || json!({ "kind": "direct", "sourceSessionIds": [session_id.clone()] });
        record["derivation"] = json!({
            "memory": direct(),
            "quality": direct(),
            "negativeMutation": direct(),
            "lifecycle": direct(),
            "loadability": direct(),
            "overlay": direct(),
            "justification": "exact physical MLX capture",
        });
        let source_session = json!({
            "id": session_id.clone(),
            "kind": "physical_mlx",
            "command": "memory-mlx-adapter",
            "sourcePath": format!("docs/calibration/sc-test/{session_id}.log"),
            "capturedAt": "2026-08-01T12:00:00Z",
            "repositories": record["repositories"].clone(),
            "hardware": record["hardware"].clone(),
            "target": {
                "tier": "q4", "mode": "text_to_image", "overlay": "none",
                "rung": "bounded_decode"
            },
            "stdoutSha256": "2".repeat(64),
            "inputs": [{
                "role": "base",
                "path": "/fixture/q4",
                "bytes": 1234,
                "sha256": "d".repeat(64),
                "repository": "SceneWorks/fixture",
                "resolvedRevision": "c".repeat(40),
                "variant": "q4"
            }],
            "outputs": [
                {
                    "role": "request",
                    "path": format!("docs/calibration/sc-test/{session_id}.request.json"),
                    "sha256": "3".repeat(64),
                    "bytes": 1024
                },
                {
                    "role": "selected_rgb",
                    "path": format!(
                        "docs/calibration/sc-test/{logical_case_id}-selected_rgb-1024x1024-{}.rgb",
                        "4".repeat(64)
                    ),
                    "sha256": "4".repeat(64),
                    "bytes": 1024 * 1024 * 3
                },
                {
                    "role": "reference_rgb",
                    "path": format!(
                        "docs/calibration/sc-test/{logical_case_id}-reference_rgb-1024x1024-{}.rgb",
                        "5".repeat(64)
                    ),
                    "sha256": "5".repeat(64),
                    "bytes": 1024 * 1024 * 3
                }
            ],
            "claims": ["memory", "quality", "negative_mutation", "lifecycle", "loadability", "overlay"],
            "result": "passed"
        });
        let document = json!({
            "schemaVersion": MEMORY_CALIBRATION_SCHEMA_VERSION,
            "harnessVersion": "sceneworks-memory-v5",
            "sourceSessions": [source_session],
            "records": [record]
        });
        let loaded = load_bundle(&document.to_string()).expect("physical MLX bundle parses");
        assert_eq!(
            loaded.source_sessions[0].kind,
            SourceSessionKind::PhysicalMlx
        );

        let mut av_document = document.clone();
        av_document["records"][0]["quality"]["audio"] = json!({
            "result": "passed",
            "sampleRateHz": 24000,
            "channels": 2,
            "sampleCount": 48000,
            "selectedPcmSha256": "a".repeat(64),
            "referencePcmSha256": "b".repeat(64),
            "maximumAbsoluteError": 0.001,
            "meanAbsoluteError": 0.0001,
            "rootMeanSquareError": 0.0002,
            "maximumAbsoluteErrorThreshold": 0.01,
            "meanAbsoluteErrorThreshold": 0.01,
            "rootMeanSquareErrorThreshold": 0.01
        });
        for (index, role) in ["selected_av", "reference_av"].into_iter().enumerate() {
            let output = &mut av_document["sourceSessions"][0]["outputs"][index + 1];
            output["role"] = json!(role);
            output["path"] = json!(format!(
                "docs/calibration/sc-test/{logical_case_id}-{role}-1024x1024-f1-{}.avbin",
                output["sha256"].as_str().expect("output digest")
            ));
            output["bytes"] = json!(16);
        }
        assert!(load_bundle(&av_document.to_string()).is_ok());
        let mut crossed_av = av_document.clone();
        crossed_av["sourceSessions"][0]["outputs"][2]["role"] = json!("reference_rgb");
        assert!(matches!(
            load_bundle(&crossed_av.to_string()),
            Err(BundleLoadError::Invalid(_))
        ));
        let mut failed_audio = av_document.clone();
        failed_audio["records"][0]["quality"]["audio"]["maximumAbsoluteError"] = json!(0.02);
        assert!(matches!(
            load_bundle(&failed_audio.to_string()),
            Err(BundleLoadError::Invalid(message)) if message.contains("audio quality")
        ));
        let mut failed_audio_result = av_document.clone();
        failed_audio_result["records"][0]["quality"]["audio"]["result"] = json!("failed");
        assert!(matches!(
            load_bundle(&failed_audio_result.to_string()),
            Err(BundleLoadError::Invalid(message)) if message.contains("audio quality")
        ));
        let mut missing_audio_derivation = av_document.clone();
        missing_audio_derivation["records"][0]
            .as_object_mut()
            .expect("record")
            .remove("sourceProvenance");
        missing_audio_derivation["records"][0]
            .as_object_mut()
            .expect("record")
            .remove("derivation");
        assert!(matches!(
            load_bundle(&missing_audio_derivation.to_string()),
            Err(BundleLoadError::Invalid(message))
                if message.contains("typed audio quality requires physical source-session derivation")
        ));
        let mut non_physical_audio_source = av_document.clone();
        non_physical_audio_source["records"][0]
            .as_object_mut()
            .expect("record")
            .remove("sourceProvenance");
        non_physical_audio_source["sourceSessions"][0]["kind"] = json!("unit_test");
        assert!(matches!(
            load_bundle(&non_physical_audio_source.to_string()),
            Err(BundleLoadError::Invalid(message))
                if message.contains("typed audio quality source must be physical_mlx")
        ));
        let mut mismatched_audio_source = av_document.clone();
        mismatched_audio_source["records"][0]
            .as_object_mut()
            .expect("record")
            .remove("sourceProvenance");
        let mismatched_session_id = format!("ims-{}", "f".repeat(20));
        let mut mismatched_session = mismatched_audio_source["sourceSessions"][0].clone();
        mismatched_session["id"] = json!(mismatched_session_id.clone());
        mismatched_session["kind"] = json!("unit_test");
        mismatched_session["sourcePath"] =
            json!("docs/calibration/sc-test/mismatched-audio-source.log");
        mismatched_audio_source["sourceSessions"]
            .as_array_mut()
            .expect("source sessions")
            .push(mismatched_session);
        mismatched_audio_source["records"][0]["derivation"]["quality"]["sourceSessionIds"] =
            json!([mismatched_session_id]);
        assert!(matches!(
            load_bundle(&mismatched_audio_source.to_string()),
            Err(BundleLoadError::Invalid(message))
                if message.contains("typed audio quality source must be physical_mlx")
        ));

        let mut ltx_document = document.clone();
        let ltx_record = &mut ltx_document["records"][0];
        ltx_record
            .as_object_mut()
            .expect("record")
            .remove("sourceProvenance");
        ltx_record["target"]["modelId"] = json!("ltx_2_5");
        ltx_record["target"]["provider"] = json!("ltx_2_5");
        ltx_record["target"]["transformerVariant"] = json!("distilled");
        ltx_record["target"]["decoder"] = json!("conv");
        ltx_document["sourceSessions"][0]["target"] = json!({
            "tier": "q4",
            "mode": "text_to_image",
            "overlay": "none",
            "transformerVariant": "distilled",
            "decoder": "conv",
            "rung": "bounded_decode"
        });
        assert!(load_bundle(&ltx_document.to_string()).is_ok());
        for (field, value) in [
            ("tier", "q8"),
            ("mode", "image_to_video"),
            ("overlay", "crossed"),
            ("rung", "resident"),
            ("transformerVariant", "dev"),
            ("decoder", "diffvae"),
        ] {
            let mut crossed = ltx_document.clone();
            crossed["sourceSessions"][0]["target"][field] = json!(value);
            if field == "tier" {
                crossed["sourceSessions"][0]["inputs"][0]["variant"] = json!(value);
            }
            assert!(
                matches!(
                    load_bundle(&crossed.to_string()),
                    Err(BundleLoadError::Invalid(message))
                        if message.contains("complete LTX pipeline identity")
                ),
                "LTX source target field {field} must match exactly"
            );
        }
        let mut missing_ltx_target = ltx_document.clone();
        missing_ltx_target["sourceSessions"][0]
            .as_object_mut()
            .expect("source session")
            .remove("target");
        assert!(matches!(
            load_bundle(&missing_ltx_target.to_string()),
            Err(BundleLoadError::Invalid(message)) if message.contains("has no target identity")
        ));

        let mut missing_receipts = document.clone();
        missing_receipts["sourceSessions"][0]["outputs"] = json!([]);
        assert!(matches!(
            load_bundle(&missing_receipts.to_string()),
            Err(BundleLoadError::Invalid(_))
        ));

        let mut duplicate_role = document.clone();
        duplicate_role["sourceSessions"][0]["outputs"][2]["role"] = json!("selected_rgb");
        assert!(matches!(
            load_bundle(&duplicate_role.to_string()),
            Err(BundleLoadError::Invalid(_))
        ));

        let mut swapped_roles = document.clone();
        swapped_roles["sourceSessions"][0]["outputs"][0]["role"] = json!("selected_rgb");
        swapped_roles["sourceSessions"][0]["outputs"][1]["role"] = json!("request");
        assert!(matches!(
            load_bundle(&swapped_roles.to_string()),
            Err(BundleLoadError::Invalid(_))
        ));

        let mut mismatched_digest = document.clone();
        mismatched_digest["sourceSessions"][0]["outputs"][1]["sha256"] = json!("6".repeat(64));
        assert!(matches!(
            load_bundle(&mismatched_digest.to_string()),
            Err(BundleLoadError::Invalid(_))
        ));

        let mut mismatched_bytes = document.clone();
        mismatched_bytes["sourceSessions"][0]["outputs"][1]["bytes"] = json!(1);
        assert!(matches!(
            load_bundle(&mismatched_bytes.to_string()),
            Err(BundleLoadError::Invalid(_))
        ));

        let mut wrong_logical_case = document.clone();
        wrong_logical_case["sourceSessions"][0]["outputs"][1]["path"] = json!(format!(
            "docs/calibration/sc-test/implan-{}-selected_rgb-1024x1024-{}.rgb",
            "0".repeat(20),
            "4".repeat(64)
        ));
        assert!(matches!(
            load_bundle(&wrong_logical_case.to_string()),
            Err(BundleLoadError::Invalid(_))
        ));

        let mut missing_derivation = document;
        missing_derivation["records"][0]
            .as_object_mut()
            .expect("record object")
            .remove("derivation");
        assert!(matches!(
            load_bundle(&missing_derivation.to_string()),
            Err(BundleLoadError::Invalid(_))
        ));
    }

    fn mlx_record(total: u64, memory_limit: u64, wired_limit: u64) -> Value {
        let mut record = complete_record();
        record["backend"] = json!("mlx");
        // sc-18864: the observed RESIDENT peak must differ from `predictedPeakBytes.overall` (200)
        // or the envelope's "observed telemetry is not overwritten by the predicted maximum"
        // assertion is vacuous. Before this story the two differed only because `wiredBytes` was
        // `active + 30` — an offset invented by the fixture to stand in for a counter MLX never had.
        record["observedMemory"]["overall"] = json!({
            "activeBytes": 230, "allocatorBytes": 240, "reclaimableBytes": 10,
        });
        record["hardware"] = json!({
            "probe": "mlx-rs",
            "memoryBytes": total,
            "model": "Fixture Mac",
            "chip": "Fixture Silicon",
            "osVersion": "26.0",
            "metalDevice": "Fixture GPU",
            "mlxMemoryLimitBytes": memory_limit,
            "wiredLimitBytes": wired_limit
        });
        record
    }

    #[test]
    fn mlx_admission_envelope_derives_foreign_demand_and_keeps_observed_distinct() {
        let gib = 1024_u64.pow(3);
        let small = load_bundle(&bundle(mlx_record(8 * gib, 6 * gib, 7 * gib)))
            .expect("valid small-host evidence");
        let small = small.records[0]
            .mlx_admission_envelope()
            .expect("MLX complete record");
        assert_eq!(small.foreign_reserve_bytes, 2 * gib);
        assert_eq!(small.capture_host_bytes, 8 * gib);
        assert_eq!(small.observed_non_reclaimable_wired_bytes, 230);
        assert_eq!(small.peak_bytes, 230);
        let required = 307;
        assert_eq!(small.required_host_bytes(), required);
        assert!(small.fits_host_bytes(required), "exact equality fits");
        assert!(
            !small.fits_host_bytes(required - 1),
            "one byte below the exact host requirement must fail"
        );

        let mid = load_bundle(&bundle(mlx_record(32 * gib, 24 * gib, 20 * gib)))
            .expect("valid mid-host evidence");
        let mid = mid.records[0]
            .mlx_admission_envelope()
            .expect("MLX complete record");
        assert_eq!(mid.foreign_reserve_bytes, 12 * gib);
        assert_ne!(small.foreign_reserve_bytes, mid.foreign_reserve_bytes);
        assert_eq!(
            mid.observed_non_reclaimable_wired_bytes, 230,
            "observed telemetry is not overwritten by a predicted/envelope maximum"
        );

        assert_eq!(
            mid.foreign_reserve_for_host_bytes(8 * gib),
            3 * gib,
            "a 12/32 capture reserve is a 3/8 reserve on an 8 GiB live host"
        );
        assert_eq!(
            mid.foreign_reserve_for_host_bytes(1),
            1,
            "capacity normalization rounds up rather than granting an extra process byte"
        );
        assert_eq!(mid.required_host_bytes_for(8 * gib), 3 * gib + 230);
        assert_eq!(
            mid.required_host_bytes(),
            368,
            "ceil(230 * 32 GiB / (32 - 12) GiB) is the true static boundary"
        );
        assert_eq!(
            mid.foreign_reserve_for_host_bytes(64 * gib),
            12 * gib,
            "capture evidence does not speculate that foreign demand grows on a larger host"
        );

        let qwen = MlxAdmissionEnvelope {
            peak_bytes: 46_305_116_160,
            observed_non_reclaimable_wired_bytes: 44_056_333_980,
            capture_host_bytes: 137_438_953_472,
            foreign_reserve_bytes: 50_394_282_940,
        };
        assert_eq!(qwen.required_host_bytes(), 73_113_341_306);
        assert!(qwen.fits_scaled_host_bytes(73_113_341_306));
        assert!(!qwen.fits_scaled_host_bytes(73_113_341_305));
        assert_eq!(
            qwen.required_host_bytes_for_peak(48_620_371_968),
            76_769_008_371,
            "a stale-widened peak gets its own proportional minimum rather than adding a live-host reserve"
        );

        let capture_branch = MlxAdmissionEnvelope {
            peak_bytes: 7 * gib,
            observed_non_reclaimable_wired_bytes: 7 * gib,
            capture_host_bytes: 8 * gib,
            foreign_reserve_bytes: 2 * gib,
        };
        assert_eq!(
            capture_branch.required_host_bytes(),
            9 * gib,
            "when the proportional solution exceeds the capture host, the absolute-reserve branch owns the minimum"
        );
        let invalid_capture = MlxAdmissionEnvelope {
            capture_host_bytes: 0,
            ..capture_branch
        };
        assert_eq!(invalid_capture.required_host_bytes(), u64::MAX);
    }

    fn exact_query() -> EvidenceQuery {
        EvidenceQuery {
            backend: Backend::Candle,
            model_id: "fixture_model".to_owned(),
            provider: "fixture_provider".to_owned(),
            tier: "q4".to_owned(),
            mode: "text_to_image".to_owned(),
            overlay: "none".to_owned(),
            transformer_variant: None,
            decoder: None,
            geometry: Geometry {
                width: 1024,
                height: 1024,
                batch: 1,
                frames: 1,
            },
            rung: StrategyRung::BoundedDecode,
            parameters: Map::from_iter([
                ("decodeTileEdge".to_owned(), json!(512)),
                ("decodeOverlap".to_owned(), json!(128)),
            ]),
            calibration: CalibrationBinding {
                abi: MEMORY_CALIBRATION_ABI,
                load_shape: LoadShapeKey::EagerMaterialization,
                fingerprint: "fixture-formula-v2".to_owned(),
                scene_works_revision: "a".repeat(40),
                matrix_source_revision: "source-tree:1111111".to_owned(),
                inference_revision: "b".repeat(40),
                inference_closure_digest: "d".repeat(64),
                artifact_repository: "SceneWorks/fixture".to_owned(),
                artifact_resolved_revision: "c".repeat(40),
                artifact_variant: "q4".to_owned(),
                resolved_path_fingerprint: "fixture@resolved:q4".to_owned(),
            },
        }
    }

    #[test]
    fn packaged_bundle_uses_the_current_schema_before_entry_calibration_fans_out() {
        // SC-15817 migrates the packaged protocol before the per-entry calibration stories run.
        // Existing MLX measurements remain available under their truthful load shapes and source
        // provenance. SC-15510 adds four eager and one deferred Z-Image records without rewriting
        // the earlier capture provenance.
        // SC-15823 then adds ten base-only runtime-complete FLUX.1 records (eight eager, two
        // deferred) without promoting them to Full completion. SC-15833 adds five deferred FLUX.2
        // runtime records and seven physical sessions without replacing any prior source receipt.
        // SC-18218 adds four eager MLX FLUX.2-dev runtime records across the q4/q8 tiers and
        // 768/1024 geometries.
        // SC-18353 adds thirteen physical MLX source sessions for the exact deferred Qwen bf16/q4
        // captures, without replacing the historical Qwen evidence they supersede for admission.
        // SC-19753 adds five Z-Image q4 records, one for each ladder rung, while
        // retaining the five historical Z-Image captures as provenance.
        // SC-16915 re-collects the MLX qwen_image and krea_2_turbo_control evidence at pin
        // a4f409ae under ABI 3, adding seventeen records (14 eager, 3 deferred) and leaving the
        // superseded 7fbcb4a2/1244b82f/96b13b66 rows in place as history — a receipt cannot be
        // re-dated onto a pin it never ran against (sc-16482).
        let bundle = load_packaged_bundle().expect("compiled bundle must parse");
        let preserved_session_ids = BTreeSet::from([
            "ims-4b4ab770efa632199d23",
            "ims-4fbfb599c1fc3e3e9dfb",
            "ims-5cf99e7d2a0b88e1dfcf",
            "ims-689c72239ec5bb84594f",
            "ims-68cd302c4d981863ae34",
            "ims-6ba27c6bb1b02924f919",
            "ims-6d120db7e473577a8666",
            "ims-7e019daeae73957fa26c",
            "ims-7e8d2d3865ddc7416364",
            "ims-80d540a194d518ccd289",
            "ims-864721b19f3af847b3b0",
            "ims-ae9e9a0008dea92bd123",
            "ims-b11bcf06f6f086d942c5",
            "ims-bd6bf873c3afa366ebbc",
            "ims-d0895f08dc090ac204c5",
            "ims-d498c23a453aae2d8f8b",
        ]);
        let flux2_sessions = BTreeMap::from([
            (
                "ims-35c1264644b37f2f655b",
                (
                    "docs/calibration/sc-15833/base-q4-resident.log",
                    StrategyRung::Resident,
                    "text_to_image",
                    "none",
                ),
            ),
            (
                "ims-c232abf85a9aa537fc14",
                (
                    "docs/calibration/sc-15833/base-q4-staged_residency.log",
                    StrategyRung::StagedResidency,
                    "text_to_image",
                    "none",
                ),
            ),
            (
                "ims-c18f56bfccc12f00acfd",
                (
                    "docs/calibration/sc-15833/base-q4-bounded_decode.log",
                    StrategyRung::BoundedDecode,
                    "text_to_image",
                    "none",
                ),
            ),
            (
                "ims-dd71e09b38731b5a6c92",
                (
                    "docs/calibration/sc-15833/base-q4-bounded_attention.log",
                    StrategyRung::BoundedAttention,
                    "text_to_image",
                    "none",
                ),
            ),
            (
                "ims-450a73e0b9599f0bf598",
                (
                    "docs/calibration/sc-15833/base-q4-bounded_transformer_residency.log",
                    StrategyRung::BoundedTransformerResidency,
                    "text_to_image",
                    "none",
                ),
            ),
            (
                "ims-7c281ce84d1447b7a533",
                (
                    "docs/calibration/sc-15833/edit-q4-resident.log",
                    StrategyRung::Resident,
                    "image_to_image",
                    "none",
                ),
            ),
            (
                "ims-714a8c8533b53fddfbe6",
                (
                    "docs/calibration/sc-15833/control-q4-resident.log",
                    StrategyRung::Resident,
                    "text_to_image",
                    "control",
                ),
            ),
        ]);
        let qwen_sessions = BTreeMap::from([
            (
                "ims-0a88e8a2c2458d260e67",
                ("bf16", StrategyRung::BoundedDecode),
            ),
            (
                "ims-0ef338a58c51e4817de8",
                ("bf16", StrategyRung::BoundedDecode),
            ),
            (
                "ims-13fca8fa2f40f7c3190c",
                ("bf16", StrategyRung::BoundedDecode),
            ),
            (
                "ims-740649850057d6213fab",
                ("bf16", StrategyRung::BoundedDecode),
            ),
            (
                "ims-7950e071813e8805705c",
                ("bf16", StrategyRung::BoundedDecode),
            ),
            (
                "ims-a266e9aff977a2d60775",
                ("bf16", StrategyRung::StagedResidency),
            ),
            ("ims-adfab948e327840be555", ("bf16", StrategyRung::Resident)),
            (
                "ims-afcf19e7b205488da74d",
                ("bf16", StrategyRung::BoundedDecode),
            ),
            (
                "ims-b4923bb54b289b41ca28",
                ("bf16", StrategyRung::BoundedAttention),
            ),
            (
                "ims-c181f62841b2d13bc390",
                ("bf16", StrategyRung::BoundedDecode),
            ),
            (
                "ims-d42d5acce36df4155e30",
                ("q4", StrategyRung::BoundedAttention),
            ),
            (
                "ims-e9d3e4897ee17296f42d",
                ("q4", StrategyRung::BoundedTransformerResidency),
            ),
            (
                "ims-f6e39653ec1d973f41cf",
                ("bf16", StrategyRung::BoundedTransformerResidency),
            ),
        ]);
        // Beyond the frozen history above sits the newer verification cohort (first populated by
        // sc-19721 at inference 75d66db5 after relevant provider-closure changes). That set is
        // deliberately NOT pinned by id/tier/rung: its ids change at every legitimate re-capture,
        // so an exact map here is a frozen-corpus gate on the one corpus that is SUPPOSED to move
        // (it was hand-bumped five times on this epic alone). The frozen sets stay pinned — they
        // are history and may never change — while the re-capture set is held to its SHAPE below:
        // physical sessions, receipts named by id under one story directory of their own, a
        // well-formed target on the shipped tier ladder, and the capture host's identity.
        let frozen_session_ids = preserved_session_ids
            .iter()
            .copied()
            .chain(flux2_sessions.keys().copied())
            .chain(qwen_sessions.keys().copied())
            .collect::<BTreeSet<_>>();
        let actual_session_ids = bundle
            .source_sessions
            .iter()
            .map(|session| session.id.as_str())
            .collect::<BTreeSet<_>>();
        // A re-capture ADDS evidence; the frozen history is retained verbatim, never rewritten.
        for id in &frozen_session_ids {
            assert!(
                actual_session_ids.contains(id),
                "frozen session {id} is missing"
            );
        }
        assert_eq!(
            bundle.source_sessions.len(),
            actual_session_ids.len(),
            "duplicate source-session ids"
        );
        let recapture_sessions = bundle
            .source_sessions
            .iter()
            .filter(|session| !frozen_session_ids.contains(session.id.as_str()))
            .collect::<Vec<_>>();
        assert!(
            !recapture_sessions.is_empty(),
            "the bundle must carry a newer verification cohort beyond the frozen history"
        );
        // One campaign lands under ONE story directory of its own, and each receipt is the
        // session's own log. The story id is PARSED, not pinned: the next campaign (a new story)
        // passes unchanged, while a receipt filed under the frozen sc-18353 directory, named after
        // a different session, or shaped like anything but a physical capture still fails.
        let mut recapture_stories = BTreeSet::new();
        let mut recapture_tiers = BTreeSet::new();
        let mut recapture_rungs = BTreeSet::new();
        for session in &recapture_sessions {
            let id = session.id.as_str();
            let suffix = id
                .strip_prefix("ims-")
                .unwrap_or_else(|| panic!("{id}: session id is not ims-prefixed"));
            assert!(
                suffix.len() == 20 && suffix.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "{id}: session id is not a 20-hex-digit ims id"
            );
            assert!(
                matches!(
                    session.kind,
                    SourceSessionKind::PhysicalCuda | SourceSessionKind::PhysicalMlx
                ),
                "{id}: a re-capture session must be a physical capture, got {:?}",
                session.kind
            );
            let (story, file) = session
                .source_path
                .strip_prefix("docs/calibration/")
                .and_then(|rest| rest.split_once('/'))
                .unwrap_or_else(|| {
                    panic!(
                        "{id}: receipt outside docs/calibration/<story>/: {}",
                        session.source_path
                    )
                });
            assert!(
                story
                    .strip_prefix("sc-")
                    .is_some_and(|digits| !digits.is_empty()
                        && digits.bytes().all(|byte| byte.is_ascii_digit())),
                "{id}: receipt directory {story} is not a story directory"
            );
            assert_ne!(
                story, "sc-18353",
                "{id}: a re-capture receipt may not be filed under the frozen sc-18353 set"
            );
            assert_eq!(
                file,
                format!("{id}.log"),
                "{id}: receipt is not the session's own log"
            );
            recapture_stories.insert(story);
            let target = session
                .target
                .as_ref()
                .unwrap_or_else(|| panic!("{id}: re-capture session has no target receipt"));
            assert!(
                ["bf16", "q8", "q4"].contains(&target.tier.as_str()),
                "{id}: tier {} is off the shipped ladder",
                target.tier
            );
            assert_eq!(target.mode, "text_to_image", "{id}");
            assert_eq!(target.overlay, "none", "{id}");
            recapture_tiers.insert(target.tier.as_str());
            recapture_rungs.insert(target.rung);
            if session.kind == SourceSessionKind::PhysicalMlx {
                let chip = session
                    .hardware
                    .extensions
                    .get("chip")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                assert!(
                    !chip.is_empty(),
                    "{id}: MLX capture without a chip identity"
                );
            }
            assert!(
                session.hardware.memory_bytes > 0,
                "{id}: capture host reports no memory"
            );
        }
        assert_eq!(
            recapture_stories.len(),
            1,
            "one re-capture campaign = one story directory, got {recapture_stories:?}"
        );
        // Coverage SHAPE, not population: a verification cohort must span the tier ladder (bf16
        // plus at least one quantized tier) and more than one rung.
        assert!(
            recapture_tiers.contains("bf16") && recapture_tiers.len() >= 2,
            "re-capture must cover bf16 plus a quantized tier, got {recapture_tiers:?}"
        );
        assert!(
            recapture_rungs.len() >= 2,
            "re-capture must cover more than one strategy rung, got {recapture_rungs:?}"
        );
        for session in &bundle.source_sessions {
            let Some((path, rung, mode, overlay)) = flux2_sessions.get(session.id.as_str()) else {
                continue;
            };
            assert_eq!(session.kind, SourceSessionKind::PhysicalCuda);
            assert_eq!(&session.source_path, path);
            let target = session.target.as_ref().expect("SC-15833 target receipt");
            assert_eq!(target.tier, "q4");
            assert_eq!(target.rung, *rung);
            assert_eq!(target.mode, *mode);
            assert_eq!(target.overlay, *overlay);
        }
        for session in &bundle.source_sessions {
            // The frozen sc-18353 set, pinned exactly — it is history and may never change. The
            // current re-capture set is shape-asserted above instead.
            let Some((tier, rung)) = qwen_sessions.get(session.id.as_str()) else {
                continue;
            };
            assert_eq!(session.kind, SourceSessionKind::PhysicalMlx);
            assert_eq!(
                session.source_path,
                format!("docs/calibration/sc-18353/{}.log", session.id)
            );
            let target = session.target.as_ref().expect("SC-18353 target receipt");
            assert_eq!(target.tier, *tier);
            assert_eq!(target.rung, *rung);
            assert_eq!(target.mode, "text_to_image");
            assert_eq!(target.overlay, "none");
            assert_eq!(
                session
                    .hardware
                    .extensions
                    .get("chip")
                    .and_then(Value::as_str),
                Some("Apple M5 Max")
            );
            assert_eq!(session.hardware.memory_bytes, 137_438_953_472);
        }
        assert!(bundle.source_sessions.iter().all(|session| {
            session.kind == SourceSessionKind::PhysicalMlx
                || (session.hardware.extensions.contains_key("deviceId")
                    && session
                        .hardware
                        .extensions
                        .contains_key("computeCapability")
                    && session.hardware.extensions.contains_key("driverVersion")
                    && session.hardware.extensions.contains_key("runtimeVersion"))
        }));
        let complete_count = bundle
            .records
            .iter()
            .filter(|record| record.status == RecordStatus::Complete)
            .count();
        // Statuses are asserted as a PARTITION rather than as pinned totals: the totals grow at
        // every re-capture (a re-capture retains superseded history and adds new records), so an
        // exact count is the same frozen-corpus gate as a pinned id set. What must hold at any
        // corpus size is that both populations exist and that together they are the whole bundle.
        assert!(complete_count > 0, "the bundle must carry complete records");
        let runtime_keys = bundle
            .records
            .iter()
            .filter(|record| record.status == RecordStatus::RuntimeComplete)
            .map(|record| (record.target.model_id.as_str(), record.strategy.rung))
            .collect::<BTreeSet<_>>();
        let expected_runtime_keys = ["flux_schnell", "flux_dev", "flux2_dev"]
            .into_iter()
            .flat_map(|model_id| {
                StrategyRung::ALL
                    .into_iter()
                    .map(move |rung| (model_id, rung))
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(runtime_keys, expected_runtime_keys);
        let runtime_complete_count = bundle
            .records
            .iter()
            .filter(|record| record.status == RecordStatus::RuntimeComplete)
            .count();
        assert!(
            runtime_complete_count > 0,
            "the bundle must carry runtime-complete records"
        );
        // sc-21715: the partition runs over ALL FOUR `RecordStatus` variants, not over the two
        // certifying ones. This used to read `records.len() == complete + runtime_complete` — the
        // same identity `summary.calibrationRunsByStatus` published as a two-key tally, and true
        // only while the corpus had never carried a `gated` or `negative_complete` receipt.
        // Admitting one (the sc-11045 five-rung capture is exactly such a receipt) would have
        // reddened this line with nothing actually wrong. Both certifying populations must still
        // be non-empty — asserted above; what the partition asserts is that no record falls
        // outside the four, so a fifth variant cannot be added without landing here.
        let gated_count = bundle
            .records
            .iter()
            .filter(|record| record.status == RecordStatus::Gated)
            .count();
        let negative_complete_count = bundle
            .records
            .iter()
            .filter(|record| record.status == RecordStatus::NegativeComplete)
            .count();
        assert_eq!(
            bundle.records.len(),
            complete_count + runtime_complete_count + gated_count + negative_complete_count,
            "every record must carry one of the four RecordStatus variants"
        );
        // Same partition posture for the load shapes: both exist, and together they are the whole
        // bundle — a record with any third shape (or none) breaks the identity.
        let eager_count = bundle
            .records
            .iter()
            .filter(|record| record.load_shape == LoadShapeKey::EagerMaterialization)
            .count();
        let deferred_count = bundle
            .records
            .iter()
            .filter(|record| record.load_shape == LoadShapeKey::DeferredMaterialization)
            .count();
        assert!(eager_count > 0 && deferred_count > 0);
        assert_eq!(bundle.records.len(), eager_count + deferred_count);
    }

    #[test]
    fn source_hardware_accepts_schema_extensions_without_opening_source_sessions() {
        let mut extended: Value = serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE)
            .expect("packaged evidence JSON");
        extended["sourceSessions"][0]["hardware"]["futureProbeMetadata"] =
            json!({ "tool": "next-generation-probe", "version": 2 });
        let bundle = load_bundle(&extended.to_string()).expect("hardware extension parses");
        assert_eq!(
            bundle.source_sessions[0].hardware.extensions["futureProbeMetadata"],
            json!({ "tool": "next-generation-probe", "version": 2 })
        );

        extended["sourceSessions"][0]["unexpectedSessionField"] = json!(true);
        assert!(matches!(
            load_bundle(&extended.to_string()),
            Err(BundleLoadError::Json(_))
        ));
    }

    #[test]
    fn runtime_complete_requires_executed_native_identity_receipt() {
        let raw: Value = serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE).unwrap();
        let mut identity = raw["records"]
            .as_array()
            .unwrap()
            .iter()
            .find(|record| record["status"] == "runtime_complete")
            .unwrap()
            .clone();
        identity["target"]["modelId"] = json!("instantid_realvisxl");
        identity["target"]["provider"] = json!("instantid");
        identity["target"]["mode"] = json!("character_image");
        identity["target"]["overlay"] = json!("identity");
        identity["target"]["referenceCount"] = json!(1);
        identity["scenarios"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|scenario| scenario["name"] == "overlay")
            .unwrap()["result"] = json!("passed");
        identity["diagnostics"] = json!({
            "adapter": "memory-candle-adapter", "execution": "executed", "blockers": [],
            "measurements": [
                { "name": "nativeIdentityExecuted", "unit": "count", "value": 1 },
                { "name": "referenceImages", "unit": "count", "value": 1 },
                { "name": "identityResidentBytes", "unit": "bytes", "value": 100 },
            ]
        });
        let validate = |value: Value| {
            let record: EvidenceRecord = serde_json::from_value(value).unwrap();
            super::validate_runtime_complete(&record, false)
        };
        assert!(validate(identity.clone()).is_ok());
        for (pointer, invalid) in [
            ("/target/provider", json!("sdxl")),
            ("/target/referenceCount", json!(0)),
            ("/diagnostics/measurements/0/value", json!(0)),
            ("/diagnostics/measurements/2/value", json!(0)),
        ] {
            let mut bad = identity.clone();
            *bad.pointer_mut(pointer).unwrap() = invalid;
            assert!(validate(bad).is_err(), "{pointer}");
        }
    }

    #[test]
    fn runtime_complete_requires_one_exact_passed_sweep_case() {
        fn runtime_record(raw: &mut Value) -> &mut Value {
            raw["records"]
                .as_array_mut()
                .expect("records array")
                .iter_mut()
                .find(|record| record["status"] == "runtime_complete")
                .expect("packaged runtime-complete record")
        }

        let mut extra: Value = serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE)
            .expect("packaged evidence JSON");
        runtime_record(&mut extra)["sweep"]["cases"]
            .as_array_mut()
            .expect("sweep cases")
            .push(json!({ "parameters": { "unexpected": 1 }, "result": "passed" }));
        assert!(matches!(
            load_bundle(&extra.to_string()),
            Err(BundleLoadError::Invalid(message))
                if message.contains("exactly one passed case matching its strategy parameters")
        ));

        let mut mismatch: Value = serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE)
            .expect("packaged evidence JSON");
        runtime_record(&mut mismatch)["sweep"]["cases"][0]["parameters"] =
            json!({ "unexpected": 1 });
        assert!(matches!(
            load_bundle(&mismatch.to_string()),
            Err(BundleLoadError::Invalid(message))
                if message.contains("exactly one passed case matching its strategy parameters")
        ));
    }

    #[test]
    fn runtime_complete_accepts_overall_only_telemetry_but_complete_requires_full_phases() {
        fn runtime_record(raw: &mut Value) -> &mut Value {
            raw["records"]
                .as_array_mut()
                .expect("records array")
                .iter_mut()
                .find(|record| record["status"] == "runtime_complete")
                .expect("packaged runtime-complete record")
        }

        let mut sparse: Value = serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE)
            .expect("packaged evidence JSON");
        let record = runtime_record(&mut sparse);
        let record_id = record["id"].as_str().expect("record id").to_owned();
        let predicted = record["predictedPeakBytes"]["overall"]
            .as_u64()
            .expect("predicted overall");
        let observed = record["observedMemory"]["overall"]["activeBytes"]
            .as_u64()
            .expect("observed active overall");
        record["predictedPeakBytes"] = json!({ "overall": predicted });
        record["observedMemory"] = json!({ "overall": { "activeBytes": observed } });

        let bundle = load_bundle(&sparse.to_string()).expect("sparse telemetry parses");
        let record = bundle
            .records
            .iter()
            .find(|record| record.id == record_id)
            .expect("sparse record survives");
        assert!(matches!(
            record.predicted_peak_bytes,
            RequiredNullable::Value(PredictedPeakBytes::RuntimeOverall(_))
        ));
        assert!(matches!(
            record.observed_memory,
            RequiredNullable::Value(ObservedMemory::RuntimeOverall(_))
        ));

        let mut overclaimed = sparse.clone();
        runtime_record(&mut overclaimed)["status"] = json!("complete");
        assert!(matches!(
            load_bundle(&overclaimed.to_string()),
            Err(BundleLoadError::Invalid(message))
                if message.contains("complete evidence requires full predicted phase telemetry")
        ));

        let mut partial = sparse;
        runtime_record(&mut partial)["predictedPeakBytes"] =
            json!({ "conditioning": 1, "overall": predicted });
        assert!(matches!(
            load_bundle(&partial.to_string()),
            Err(BundleLoadError::Json(_))
        ));
    }

    /// sc-18864 helpers: reach the first MLX record carrying full phase telemetry in the packaged
    /// bundle, by status. Kept separate from the `runtime_record` helpers above so a change to one
    /// status's fixture cannot silently retarget the other's guards.
    fn packaged_mlx_record<'a>(raw: &'a mut Value, status: &str) -> &'a mut Value {
        raw["records"]
            .as_array_mut()
            .expect("records array")
            .iter_mut()
            .find(|record| {
                record["status"] == status
                    && record["hardware"]["wiredLimitBytes"].is_number()
                    && record["observedMemory"]["conditioning"].is_object()
            })
            .expect("packaged MLX record with full phase telemetry")
    }

    fn set_uniform_phases(record: &mut Value, active: u64, reclaimable: u64) {
        let phase = json!({
            "activeBytes": active,
            "allocatorBytes": active + reclaimable,
            "reclaimableBytes": reclaimable,
        });
        record["observedMemory"] = json!({
            "conditioning": phase,
            "denoise": phase,
            "decode": phase,
            "overall": phase,
        });
    }

    /// sc-18864, GUARD 1 — the aliases are UNREPRESENTABLE, not merely rejected.
    ///
    /// `Phase` is `deny_unknown_fields` and carries no `deviceBytes`/`wiredBytes`, so a record
    /// asserting `wiredBytes > wiredLimitBytes` cannot be parsed at all. Both aliases are mutated
    /// individually: asserting them together would prove only that the pair is refused.
    #[test]
    fn phase_telemetry_cannot_represent_device_or_wired_aliases() {
        let clean: Value =
            serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE).expect("packaged evidence");
        assert!(
            load_bundle(&clean.to_string()).is_ok(),
            "the unmutated packaged bundle must load, or the mutations below prove nothing"
        );

        for alias in ["deviceBytes", "wiredBytes"] {
            let mut aliased = clean.clone();
            let record = packaged_mlx_record(&mut aliased, "runtime_complete");
            let wired_limit = record["hardware"]["wiredLimitBytes"]
                .as_u64()
                .expect("wired limit");
            // The exact shape every committed MLX record used to carry: an alias above the ceiling.
            record["observedMemory"]["overall"][alias] = json!(wired_limit + 1);
            assert!(
                matches!(
                    load_bundle(&aliased.to_string()),
                    Err(BundleLoadError::Json(_))
                ),
                "{alias} must be unrepresentable, not validated"
            );
        }
    }

    /// sc-18864, GUARD 2 — `allocatorBytes` is DERIVED, so the rule is an identity.
    ///
    /// The pre-fix rule was `allocator >= active`, which is what let one number wear three names.
    /// Each side of the identity is broken on its own; breaking both at once would leave either
    /// term untested.
    #[test]
    fn allocator_bytes_must_equal_active_plus_reclaimable() {
        let clean: Value =
            serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE).expect("packaged evidence");
        assert!(load_bundle(&clean.to_string()).is_ok());

        for field in ["allocatorBytes", "reclaimableBytes"] {
            let mut drifted = clean.clone();
            let record = packaged_mlx_record(&mut drifted, "complete");
            let current = record["observedMemory"]["decode"][field]
                .as_u64()
                .expect("decode field");
            record["observedMemory"]["decode"][field] = json!(current + 1);
            assert!(
                matches!(
                    load_bundle(&drifted.to_string()),
                    Err(BundleLoadError::Invalid(message))
                        if message.contains("phase metrics are internally inconsistent")
                ),
                "{field} drifting from the derivation must be refused"
            );
        }
    }

    /// sc-18864, GUARD 3 — the wired ceiling is checked on `runtime_complete` too.
    ///
    /// It was checked only on `complete` before, which is exactly how three `mlx:flux2_dev`
    /// runtime-complete records shipped claiming up to 26.0 GB more wired residency than the probed
    /// limit. Both directions are exercised at the boundary: `limit` loads, `limit + 1` does not.
    #[test]
    fn runtime_complete_checks_the_wired_ceiling_against_resident_bytes() {
        let clean: Value =
            serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE).expect("packaged evidence");

        let mut at_limit = clean.clone();
        let record = packaged_mlx_record(&mut at_limit, "runtime_complete");
        let wired_limit = record["hardware"]["wiredLimitBytes"]
            .as_u64()
            .expect("wired limit");
        set_uniform_phases(record, wired_limit, 0);
        assert!(
            load_bundle(&at_limit.to_string()).is_ok(),
            "resident bytes exactly at the wired ceiling must be admissible"
        );

        let mut over_limit = clean;
        let record = packaged_mlx_record(&mut over_limit, "runtime_complete");
        set_uniform_phases(record, wired_limit + 1, 0);
        assert!(matches!(
            load_bundle(&over_limit.to_string()),
            Err(BundleLoadError::Invalid(message))
                if message.contains("observed wired memory exceeds hardware")
        ));
    }

    /// sc-18864, GUARD 4 and the story's headline claim: a soundly-measured MLX capture whose
    /// allocator BOUND exceeds the host is admissible, while one whose RESIDENT peak does is not.
    ///
    /// The numbers are `imc-2c064567893ea869006e`'s `observedMemory.overall` pair verbatim — a q8
    /// LTX render that completed, returned all 121 frames and was bit-identical on warm repeat, yet
    /// reported `observedMemory.overall.deviceBytes` of 142.6 GB against a 137.4 GB host and was
    /// refused promotion for it. `allocatorBytes` still carries that 142.6 GB, because it is a real
    /// upper bound across two instants; it is simply not the quantity a host-capacity check may use.
    #[test]
    fn a_sound_mlx_capture_reaches_runtime_complete_despite_an_over_host_allocator_bound() {
        const LTX_RESIDENT: u64 = 37_931_479_408;
        const LTX_RECLAIMABLE: u64 = 104_716_839_452;

        let clean: Value =
            serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE).expect("packaged evidence");

        let mut sound = clean.clone();
        let record = packaged_mlx_record(&mut sound, "runtime_complete");
        let host_bytes = record["hardware"]["memoryBytes"]
            .as_u64()
            .expect("host bytes");
        assert!(
            LTX_RESIDENT + LTX_RECLAIMABLE > host_bytes && LTX_RESIDENT < host_bytes,
            "the fixture must be the discriminating case: bound over the host, resident under it"
        );
        set_uniform_phases(record, LTX_RESIDENT, LTX_RECLAIMABLE);
        let record_id = record["id"].as_str().expect("record id").to_owned();
        let bundle = load_bundle(&sound.to_string()).expect("sound capture parses");
        let loaded = bundle
            .records
            .iter()
            .find(|record| record.id == record_id)
            .expect("sound record survives");
        assert_eq!(loaded.status, RecordStatus::RuntimeComplete);
        let RequiredNullable::Value(observed) = &loaded.observed_memory else {
            panic!("sound record keeps its observed telemetry");
        };
        assert_eq!(observed.overall_non_reclaimable_bytes(), LTX_RESIDENT);
        assert_eq!(
            observed
                .full()
                .expect("full phases")
                .overall
                .allocator_bytes,
            LTX_RESIDENT + LTX_RECLAIMABLE,
            "the co-existence bound is retained, not clamped away"
        );

        // The host-capacity check is still live: move the RESIDENT peak over the host and it bites.
        let mut over_host = clean;
        let record = packaged_mlx_record(&mut over_host, "runtime_complete");
        set_uniform_phases(record, host_bytes + 1, 0);
        assert!(matches!(
            load_bundle(&over_host.to_string()),
            Err(BundleLoadError::Invalid(message))
                if message.contains("observed resident memory exceeds hardware")
        ));
    }

    /// sc-22738: a version stamp is a re-capture signal for the probe tooling, not a runtime
    /// input. A bundle (or a record) whose `schemaVersion` / `harnessVersion` drifted still loads
    /// and still serves its well-formed records; only a bundle that does not parse or validate is
    /// refused. MUTATION: restoring the pre-22738 version pre-scan in `load_bundle` (or the
    /// per-record harness check in `validate_record`) turns the first three assertions red.
    #[test]
    fn version_drift_still_loads_but_bad_json_is_an_error() {
        let drifted = load_bundle(
            r#"{"schemaVersion":2,"harnessVersion":"sceneworks-memory-v3","records":[]}"#,
        )
        .expect("bundle version drift is neither a parse failure nor a demotion");
        assert_eq!(drifted.schema_version, 2);
        assert_eq!(drifted.harness_version, "sceneworks-memory-v3");
        let drifted = load_bundle(r#"{"schemaVersion":6,"harnessVersion":"old","records":[]}"#)
            .expect("harness drift is neither a parse failure nor a demotion");
        assert_eq!(drifted.harness_version, "old");
        let mut record_drifted = complete_record();
        record_drifted["harnessVersion"] = json!("old-record");
        let drifted = load_bundle(&bundle(record_drifted))
            .expect("record harness drift is neither a parse failure nor a demotion");
        assert_eq!(drifted.records.len(), 1);
        assert_eq!(drifted.records[0].harness_version, "old-record");
        assert!(
            matches!(
                drifted.evidence_for(&exact_query()),
                EvidenceVerdict::Verified(_)
            ),
            "a record from an older harness is served exactly as a current one"
        );
        let mut missing_load_shape = complete_record();
        missing_load_shape
            .as_object_mut()
            .expect("fixture object")
            .remove("loadShape");
        assert!(
            matches!(
                load_bundle(&bundle(missing_load_shape)),
                Err(BundleLoadError::Json(_))
            ),
            "a current record without its measured loadShape must fail to parse, not default"
        );
        assert!(matches!(
            load_bundle(r#"{"harnessVersion":"sceneworks-memory-v5","records":[]}"#),
            Err(BundleLoadError::Json(_))
        ));
        let mut missing_record_harness = complete_record();
        missing_record_harness
            .as_object_mut()
            .expect("fixture object")
            .remove("harnessVersion");
        assert!(matches!(
            load_bundle(&bundle(missing_record_harness)),
            Err(BundleLoadError::Json(_))
        ));
        let mut legacy_without_composition = complete_record();
        legacy_without_composition["strategy"]
            .as_object_mut()
            .expect("strategy object")
            .remove("engagedRungs");
        assert!(matches!(
            load_bundle(&bundle(legacy_without_composition)),
            Err(BundleLoadError::Json(_))
        ));
        let mut noncanonical_composition = complete_record();
        noncanonical_composition["strategy"]["engagedRungs"] =
            json!(["bounded_decode", "resident"]);
        assert!(matches!(
            load_bundle(&bundle(noncanonical_composition)),
            Err(BundleLoadError::Invalid(message)) if message.contains("canonical set")
        ));
        let mut wrong_typed_record_harness = complete_record();
        wrong_typed_record_harness["harnessVersion"] = json!(3);
        assert!(matches!(
            load_bundle(&bundle(wrong_typed_record_harness)),
            Err(BundleLoadError::Json(_))
        ));
        assert!(matches!(
            load_bundle(&bundle(json!(7))),
            Err(BundleLoadError::Json(_))
        ));
        assert!(matches!(load_bundle("{"), Err(BundleLoadError::Json(_))));
    }

    #[test]
    fn ltx25_records_require_typed_transformer_and_decoder_identity() {
        let mut ltx = complete_record();
        ltx["target"]["modelId"] = json!("ltx_2_5");
        ltx["target"]["provider"] = json!("ltx_2_5");
        ltx["target"]["transformerVariant"] = json!("distilled");
        ltx["target"]["decoder"] = json!("diffvae");

        let loaded = load_bundle(&bundle(ltx.clone())).expect("typed LTX-2.5 record parses");
        assert_eq!(
            loaded.records[0].target.transformer_variant,
            Some(Ltx25TransformerVariant::Distilled)
        );
        assert_eq!(
            loaded.records[0].target.decoder,
            Some(Ltx25Decoder::DiffVae)
        );

        for field in ["transformerVariant", "decoder"] {
            let mut missing = ltx.clone();
            missing["target"]
                .as_object_mut()
                .expect("target object")
                .remove(field);
            assert!(
                matches!(
                    load_bundle(&bundle(missing)),
                    Err(BundleLoadError::Invalid(message))
                        if message.contains("must identify transformerVariant and decoder")
                ),
                "{field} must be required for LTX-2.5"
            );
        }

        let mut invalid = ltx;
        invalid["target"]["decoder"] = json!("native");
        assert!(matches!(
            load_bundle(&bundle(invalid)),
            Err(BundleLoadError::Json(_))
        ));
    }

    #[test]
    fn ltx25_queries_match_the_typed_pipeline_identity() {
        let mut ltx = complete_record();
        ltx["target"]["modelId"] = json!("ltx_2_5");
        ltx["target"]["provider"] = json!("ltx_2_5");
        ltx["target"]["transformerVariant"] = json!("distilled");
        ltx["target"]["decoder"] = json!("conv");
        let bundle = load_bundle(&bundle(ltx)).expect("typed LTX-2.5 record parses");
        let mut query = exact_query();
        query.model_id = "ltx_2_5".to_owned();
        query.provider = "ltx_2_5".to_owned();
        query.transformer_variant = Some(Ltx25TransformerVariant::Distilled);
        query.decoder = Some(Ltx25Decoder::Conv);
        assert!(matches!(
            bundle.evidence_for(&query),
            EvidenceVerdict::Verified(_)
        ));

        query.decoder = Some(Ltx25Decoder::DiffVae);
        assert_eq!(bundle.evidence_for(&query), EvidenceVerdict::Unknown);
        query.decoder = None;
        assert_eq!(bundle.evidence_for(&query), EvidenceVerdict::Unknown);
        query.decoder = Some(Ltx25Decoder::Conv);
        query.transformer_variant = Some(Ltx25TransformerVariant::Dev);
        assert_eq!(bundle.evidence_for(&query), EvidenceVerdict::Unknown);
    }

    #[test]
    fn both_hardware_contract_arms_parse_and_unknown_fields_fail_closed() {
        let mut mlx = complete_record();
        mlx["hardware"] = json!({
            "probe": "system_profiler",
            "memoryBytes": 128000,
            "model": "Mac16,5",
            "chip": "Apple M4 Max",
            "osVersion": "15.7",
            "metalDevice": "Apple M4 Max",
            "mlxMemoryLimitBytes": 96000,
            "wiredLimitBytes": 80000
        });
        mlx["backend"] = json!("mlx");
        assert!(load_bundle(&bundle(mlx)).is_ok());

        let mut extra = complete_record();
        extra["target"]["futureField"] = json!(true);
        assert!(matches!(
            load_bundle(&bundle(extra)),
            Err(BundleLoadError::Json(_))
        ));

        let mut mismatch = complete_record();
        mismatch["backend"] = json!("mlx");
        assert!(matches!(
            load_bundle(&bundle(mismatch)),
            Err(BundleLoadError::Invalid(_))
        ));
    }

    #[test]
    fn conditional_complete_contract_is_enforced_by_the_reader() {
        for (field, value) in [
            ("predictedPeakBytes", Value::Null),
            ("observedMemory", Value::Null),
            ("negativeMutation", Value::Null),
        ] {
            let mut record = complete_record();
            record[field] = value;
            assert!(matches!(
                load_bundle(&bundle(record)),
                Err(BundleLoadError::Invalid(_))
            ));
        }
        let mut dirty = complete_record();
        dirty["repositories"]["sceneWorks"]["dirty"] = json!(true);
        assert!(matches!(
            load_bundle(&bundle(dirty)),
            Err(BundleLoadError::Invalid(_))
        ));
    }

    #[test]
    fn schema_minimal_negative_complete_quality_loads() {
        let mut record = complete_record();
        record["status"] = json!("negative_complete");
        record["predictedPeakBytes"] = Value::Null;
        record["observedMemory"] = Value::Null;
        record["quality"] = json!({
            "contract": "tolerance",
            "maximumErrorThreshold": 0.08,
            "meanErrorThreshold": 0.01
        });
        let strategy_parameters = record["strategy"]["parameters"].clone();
        record["negativeMutation"]["parameters"] = strategy_parameters;

        assert!(
            load_bundle(&bundle(record)).is_ok(),
            "negative_complete requires thresholds, not positive-case measured quality"
        );
    }

    #[test]
    fn exact_envelope_verifies_and_nonmatching_records_are_unknown() {
        let bundle = loaded_bundle();
        assert!(matches!(
            bundle.evidence_for(&exact_query()),
            EvidenceVerdict::Verified(_)
        ));

        let mut query = exact_query();
        query.model_id = "other".to_owned();
        assert_eq!(bundle.evidence_for(&query), EvidenceVerdict::Unknown);
    }

    #[test]
    fn fingerprint_inference_and_abi_mutations_are_stale_but_source_revisions_are_provenance() {
        let bundle = loaded_bundle();

        let mut fingerprint = exact_query();
        fingerprint.calibration.fingerprint.push_str("-mutated");
        assert_eq!(
            bundle.evidence_for(&fingerprint),
            EvidenceVerdict::Mismatch(EvidenceMismatchReason::CalibrationFingerprint)
        );

        let mut scene_works = exact_query();
        scene_works.calibration.scene_works_revision = "c".repeat(40);
        assert!(matches!(
            bundle.evidence_for(&scene_works),
            EvidenceVerdict::Verified(_)
        ));

        // sc-17774: the inference REVISION is provenance and moving it changes nothing. Before this
        // change the same mutation returned `Stale`, which is why an inference commit to any model
        // demoted every model's measurements.
        let mut inference = exact_query();
        inference.calibration.inference_revision = "d".repeat(40);
        assert!(matches!(
            bundle.evidence_for(&inference),
            EvidenceVerdict::Verified(_)
        ));

        // sc-22738: the provider's compile closure is capture provenance too. A binding whose
        // digest no longer matches the record's verifies exactly as a matching one — currency is
        // what the probe tooling re-captures on, never what the runtime demotes on. MUTATION:
        // restoring an `InferenceClosure` arm in `evidence_for` turns this red.
        let mut closure = exact_query();
        closure.calibration.inference_closure_digest = "e".repeat(64);
        assert!(matches!(
            bundle.evidence_for(&closure),
            EvidenceVerdict::Verified(_)
        ));

        let mut matrix = exact_query();
        matrix.calibration.matrix_source_revision = "source-tree:2222222".to_owned();
        assert!(matches!(
            bundle.evidence_for(&matrix),
            EvidenceVerdict::Verified(_)
        ));

        let mut artifact_repository = exact_query();
        artifact_repository.calibration.artifact_repository = "other/repo".to_owned();
        assert_eq!(
            bundle.evidence_for(&artifact_repository),
            EvidenceVerdict::Mismatch(EvidenceMismatchReason::ArtifactRepository)
        );

        let mut artifact_revision = exact_query();
        artifact_revision.calibration.artifact_resolved_revision = "d".repeat(40);
        assert_eq!(
            bundle.evidence_for(&artifact_revision),
            EvidenceVerdict::Mismatch(EvidenceMismatchReason::ArtifactResolvedRevision)
        );

        let mut artifact_variant = exact_query();
        artifact_variant.calibration.artifact_variant = "q8".to_owned();
        assert_eq!(
            bundle.evidence_for(&artifact_variant),
            EvidenceVerdict::Mismatch(EvidenceMismatchReason::ArtifactVariant)
        );

        let mut path = exact_query();
        path.calibration.resolved_path_fingerprint = "different".to_owned();
        assert_eq!(
            bundle.evidence_for(&path),
            EvidenceVerdict::Mismatch(EvidenceMismatchReason::ResolvedPathFingerprint)
        );

        let mut abi = exact_query();
        abi.calibration.abi += 1;
        assert_eq!(
            bundle.evidence_for(&abi),
            EvidenceVerdict::Mismatch(EvidenceMismatchReason::CalibrationAbi)
        );
    }

    /// SC-18353's physical-receipt requirement is a statement about HOW a Qwen q4/bf16 number was
    /// measured, so since sc-22738 it is asked of every such record regardless of the closure it
    /// was captured under — the closure no longer selects which records the rule applies to.
    #[test]
    fn qwen_q4_evidence_without_physical_mlx_provenance_is_a_mismatch_under_any_closure() {
        let mut record = mlx_record(
            128 * 1024 * 1024 * 1024,
            120 * 1024 * 1024 * 1024,
            96 * 1024 * 1024 * 1024,
        );
        record["target"]["modelId"] = json!("qwen_image");
        record["target"]["provider"] = json!("qwen_image");
        record["target"]["tier"] = json!("q4");
        record["loadability"]["resolvedPathFingerprint"] = json!("fixture@resolved:q4");
        let bundle = load_bundle(&bundle(record)).expect("legacy Qwen receipt remains history");
        let mut query = exact_query();
        query.backend = Backend::Mlx;
        query.model_id = "qwen_image".to_owned();
        query.provider = "qwen_image".to_owned();

        assert_eq!(
            bundle.evidence_for(&query),
            EvidenceVerdict::Mismatch(EvidenceMismatchReason::PhysicalMlxProvenance)
        );

        query.calibration.inference_closure_digest = "e".repeat(64);
        assert_eq!(
            bundle.evidence_for(&query),
            EvidenceVerdict::Mismatch(EvidenceMismatchReason::PhysicalMlxProvenance),
            "the closure digest neither selects nor waives the provenance requirement"
        );
    }

    #[test]
    fn geometry_and_sweep_require_exact_containment() {
        let bundle = loaded_bundle();

        let mut geometry = exact_query();
        geometry.geometry.width = 512;
        assert_eq!(
            bundle.evidence_for(&geometry),
            EvidenceVerdict::OutOfEnvelope
        );

        let mut parameters = exact_query();
        parameters
            .parameters
            .insert("decodeTileEdge".to_owned(), json!([384, 512]));
        assert_eq!(
            bundle.evidence_for(&parameters),
            EvidenceVerdict::OutOfEnvelope
        );

        let mut unexecuted = exact_query();
        unexecuted
            .parameters
            .insert("decodeTileEdge".to_owned(), json!(640));
        assert_eq!(
            bundle.evidence_for(&unexecuted),
            EvidenceVerdict::OutOfEnvelope
        );
    }

    /// sc-22738: a runtime-complete record declaring `quality.warmPasses: 0` — a single-render
    /// video capture — is accepted with `result: not_run` and no comparison figure, and refused
    /// the moment it carries a figure it could not have measured or claims a pass it did not run.
    /// Records without the declaration keep every previous requirement.
    #[test]
    fn runtime_complete_accepts_a_declared_zero_warm_pass_quality_as_not_measured() {
        fn runtime_record(raw: &mut Value) -> &mut Value {
            raw["records"]
                .as_array_mut()
                .expect("records array")
                .iter_mut()
                .find(|record| record["status"] == "runtime_complete")
                .expect("packaged runtime-complete record")
        }
        let mut single: Value = serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE)
            .expect("packaged evidence JSON");
        let thresholds = runtime_record(&mut single)["quality"].clone();
        runtime_record(&mut single)["quality"] = json!({
            "contract": "one measured render; NOT MEASURED: no warm pass",
            "result": "not_run",
            "warmPasses": 0,
            "maximumErrorThreshold": thresholds["maximumErrorThreshold"],
            "meanErrorThreshold": thresholds["meanErrorThreshold"],
            "rootMeanSquareErrorThreshold": thresholds["rootMeanSquareErrorThreshold"],
        });
        load_bundle(&single.to_string()).expect("a declared unrun comparison is not a refusal");

        type Doctoring = (fn(&mut Value), &'static str);
        let doctorings: [Doctoring; 4] = [
            (
                |quality| quality["result"] = json!("passed"),
                "must be not_run",
            ),
            (
                |quality| quality["maximumError"] = json!(0.0),
                "cannot have measured",
            ),
            (
                |quality| {
                    quality
                        .as_object_mut()
                        .unwrap()
                        .remove("maximumErrorThreshold");
                },
                "threshold evidence is incomplete",
            ),
            // Without the declaration the previous requirement stands: not_run is refused.
            (
                |quality| {
                    quality.as_object_mut().unwrap().remove("warmPasses");
                },
                "did not pass",
            ),
        ];
        for (mutate, expected) in doctorings {
            let mut doctored = single.clone();
            mutate(&mut runtime_record(&mut doctored)["quality"]);
            assert!(
                matches!(
                    load_bundle(&doctored.to_string()),
                    Err(BundleLoadError::Invalid(message)) if message.contains(expected)
                ),
                "{expected}"
            );
        }
    }

    #[test]
    fn reference_cardinality_is_an_optional_typed_capture_identity() {
        use super::Target;
        let raw: Value = serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE).unwrap();
        let mut target = raw["records"][0]["target"].clone();
        let original: Target = serde_json::from_value(target.clone()).unwrap();
        assert_eq!(original.reference_count, None);
        target["referenceCount"] = json!(1);
        let reference: Target = serde_json::from_value(target.clone()).unwrap();
        assert_eq!(reference.reference_count, Some(1));
        target["referenceCount"] = json!(-1);
        assert!(serde_json::from_value::<Target>(target).is_err());
    }

    /// sc-22738: a physical A/V session of ONE render carries `selected_av` alone, and the typed
    /// audio comparison is coupled to the `reference_av` receipt rather than to the A/V kind.
    #[test]
    fn a_single_render_av_session_needs_no_audio_comparison_and_a_reference_needs_one() {
        let mut raw: Value = serde_json::from_str(PACKAGED_MEMORY_CALIBRATION_EVIDENCE)
            .expect("packaged evidence JSON");
        let repositories = raw["records"][0]["repositories"].clone();
        let record: EvidenceRecord =
            serde_json::from_value(raw["records"][0].take()).expect("packaged record parses");
        let session = |roles: &[&str]| -> SourceSession {
            serde_json::from_value(json!({
                "id": "ims-0123456789abcdefabcd",
                "kind": "physical_mlx",
                "command": "[]",
                "sourcePath": "docs/calibration/x/ims-0123456789abcdefabcd.log",
                "capturedAt": record.captured_at,
                "repositories": repositories,
                "hardware": { "probe": "p", "memoryBytes": 1 },
                "stdoutSha256": "a".repeat(64),
                "inputs": [],
                "outputs": roles.iter().map(|role| json!({
                    "role": role,
                    "path": format!(
                        "docs/calibration/x/{}-{role}-{}x{}-f{}-{}.avbin",
                        record.logical_case_id,
                        record.target.geometry.width,
                        record.target.geometry.height,
                        record.target.geometry.frames,
                        "b".repeat(64)
                    ),
                    "sha256": "b".repeat(64),
                    "bytes": 1,
                })).collect::<Vec<_>>(),
                "claims": ["memory"],
                "result": "passed",
            }))
            .expect("session parses")
        };
        assert!(
            record.quality.audio.is_none(),
            "the packaged record carries no audio"
        );
        validate_physical_mlx_outputs_against_record(&record, &session(&["selected_av"]))
            .expect("one selected render, no comparison, no audio block");
        let error = validate_physical_mlx_outputs_against_record(
            &record,
            &session(&["selected_av", "reference_av"]),
        )
        .unwrap_err();
        assert!(
            error.contains("reference A/V receipt and typed audio quality"),
            "{error}"
        );
        let error =
            validate_physical_mlx_outputs_against_record(&record, &session(&["reference_av"]))
                .unwrap_err();
        assert!(error.contains("no selected_av render"), "{error}");
    }
}
