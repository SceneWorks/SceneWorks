use mlx_rs::memory::{get_memory_limit, set_memory_limit, set_wired_limit};
use runtime_macos::gen_core::tiling::{SpatialTiling, TilingConfig, VaeTiling};
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::time::Duration;

pub(super) const LTX_MAX_THRESHOLD: f64 = 3.0 / 255.0;
pub(super) const LTX_MEAN_THRESHOLD: f64 = 1.0 / 255.0;
pub(super) const LTX_RMS_THRESHOLD: f64 = 1.5 / 255.0;

pub(super) const LTX_PROVIDER: &str = "ltx_2_3";
pub(super) const LTX_PLAIN_EXECUTION_PATH: &str = "the MLX LTX-2.3 base-only text-to-video path";
/// How [`diagnostic_video_frames`] names this lane when it refuses a non-video output. Extracted
/// verbatim from that function's own messages when the second video arm made the label a parameter
/// (sc-18663), so LTX's refusals are unchanged.
pub(super) const LTX_VIDEO_LABEL: &str = "MLX LTX-2.3";
/// Every numeric tier the `mlx:ltx_2_3` family ships, and therefore every tier that has a
/// production calibration identity. Kept beside [`ltx_calibration_fingerprint`] so the identity
/// family and the plan parser cannot disagree about the inventory.
pub(super) const LTX_TIERS: [&str; 3] = ["bf16", "q4", "q8"];
/// The tier the engine's retained [`mlx_gen_ltx::memory_strategy::CALIBRATION_FINGERPRINT`] names,
/// READ off the pinned crate rather than spelled here.
///
/// LTX's retained key carries no tier token (`sc-20772-ltx-2-3-mlx-memory-ladder-v2`), so nothing
/// in the string itself says which tier it belongs to; the engine's `CALIBRATED_TIER` is the only
/// source of that fact. Binding to it means a re-tiered engine moves this family's bare member
/// with it, and `every_planned_ltx_mlx_row_names_the_identity_this_arm_mints_for_its_tier` then
/// reds until the plan follows — the plan is bound to the same source, so the two cannot drift
/// apart silently. `the_ltx_identity_family_is_the_engines_retained_key_with_a_tier_token` binds
/// every member to the engine's own weights-free minting function, byte for byte.
pub(super) const LTX_CALIBRATED_TIER: &str = runtime_macos::calibration::ltx::memory_strategy::CALIBRATED_TIER;

/// One fixed seed for every `mlx:ltx_2_3` fixture
/// (`ltx-2-3-mlx-<tier>-<width>x<height>-f<frames>-fps<fps>-seed18946`). Historical SC-18810
/// evidence remains bound to seed 18808 and is never relabelled.
pub(super) const LTX_SEED: u64 = 18946;
// SC-19642 incident evidence. These are the exact immutable tier inventories prepared for
// SC-18946, not estimates. The q4 f305 provider reached the kernel-maintained physical footprint
// below before the host watchdog panicked. A soft MLX allocator limit cannot make these safe: MLX
// documents that one allocation may exceed it, and an in-process monitor can stall with Metal.
pub(super) const LTX_Q4_INVENTORY_BYTES: u64 = 20_467_690_460;
pub(super) const LTX_Q8_INVENTORY_BYTES: u64 = 29_728_720_716;
pub(super) const LTX_BF16_INVENTORY_BYTES: u64 = 47_092_811_992;
pub(super) const LTX_Q4_F305_CRASH_FOOTPRINT_BYTES: u64 = 96_970_084_480;
/// The exact q8 text-encoder + transformer co-staged safetensor arithmetic captured by SC-18808 at
/// 768x512x97. This is not a historical `phys_footprint` measurement or a complete-load bound: the
/// canary deliberately reuses the smaller value as a conservative external stop, with separate
/// host-pressure gates. It must never be reused to admit a campaign row.
pub(super) const LTX_CANARY_MAX_FOOTPRINT_BYTES: u64 = 53_347_146_863;
pub(super) const LTX_CANARY_MAX_RUNTIME_SECONDS: f64 = 1_800.0;
pub(super) const LTX_CANARY_WATCHDOG_PROTOCOL: &str = "sceneworks-memory-watchdog-v1";
pub(super) const LTX_PROVIDER_PHASE_PROTOCOL: &str = "sceneworks-provider-phase-v1";
pub(super) const LTX_CAMPAIGN_ENTRY_PHASE_PROFILE: &str = "campaign-entry";
pub(super) const LTX_BOUNDED_CARRIER_PHASE_PROFILE: &str = "bounded-carrier";
pub(super) const LTX_BOUNDED_CAMPAIGN_PHASE_PROFILE: &str = "bounded-campaign-entry";
pub(super) const LTX_PROVIDER_PHASE_NAMES: [&str; 10] = [
    "common_load",
    "primary_conditioning",
    "primary_denoise",
    "primary_decode",
    "lifecycle_warm_repeat",
    "lifecycle_cancel",
    "lifecycle_cancel_recovery",
    "lifecycle_error",
    "lifecycle_error_recovery",
    "cleanup",
];
pub(super) const LTX_BOUNDED_CARRIER_PHASE_NAMES: [&str; 5] = [
    "common_load",
    "primary_conditioning",
    "primary_denoise",
    "primary_decode",
    "cleanup",
];
pub(super) const LTX_CANARY_WIDTH: u32 = 256;
pub(super) const LTX_CANARY_HEIGHT: u32 = 256;
pub(super) const LTX_CANARY_FRAMES: u32 = 9;
pub(super) const LTX_CANARY_FPS: u32 = 24;
pub(super) const LTX_CANARY_SEED: u64 = 1234;
pub(super) const LTX_CANARY_TILE_EDGE: u32 = 192;
pub(super) const LTX_CANARY_OVERLAP: u32 = 64;
pub(super) const LTX_CANARY_FIXTURE: &str = "ltx-2-3-mlx-q4-256x256-f9-fps24-seed1234-safety-canary";
pub(super) const LTX_PRODUCT_CANARY_WIDTH: u32 = 768;
pub(super) const LTX_PRODUCT_CANARY_HEIGHT: u32 = 512;
pub(super) const LTX_PRODUCT_CANARY_FRAMES: u32 = 97;
pub(super) const LTX_PRODUCT_CANARY_FPS: u32 = 24;
pub(super) const LTX_PRODUCT_CANARY_FIXTURE: &str =
    "ltx-2-3-mlx-q4-768x512-f97-fps24-seed1234-product-envelope-canary";
pub(super) const LTX_CAMPAIGN_ENTRY_ACTION: &str = "campaign_entry";
pub(super) const LTX_CAMPAIGN_ENTRY_IDENTITY: &str = "sc-20191-q4-768x512-f121-fps30-staged-v1";
pub(super) const LTX_CAMPAIGN_ENTRY_LOGICAL_CASE_ID: &str = "implan-9b107d4d1ca0d61d4faa";
pub(super) const LTX_CAMPAIGN_ENTRY_FIXTURE: &str = "ltx-2-3-mlx-q4-768x512-f121-fps30-seed18946";
pub(super) const LTX_CAMPAIGN_ENTRY_WIDTH: u32 = 768;
pub(super) const LTX_CAMPAIGN_ENTRY_HEIGHT: u32 = 512;
pub(super) const LTX_CAMPAIGN_ENTRY_FRAMES: u32 = 121;
pub(super) const LTX_CAMPAIGN_ENTRY_FPS: u32 = 30;
pub(super) const LTX_BOUNDED_CARRIER_ACTION: &str = "bounded_carrier_proof";
pub(super) const LTX_BOUNDED_CARRIER_IDENTITY: &str = "sc-20254-q4-768x512-f121-fps30-bounded-192-64-v1";
pub(super) const LTX_BOUNDED_CARRIER_LOGICAL_CASE_ID: &str =
    "diagnostic-sc20254-q4-768x512-f121-fps30-bounded-192-64";
pub(super) const LTX_BOUNDED_CARRIER_FIXTURE: &str =
    "ltx-2-3-mlx-q4-768x512-f121-fps30-seed18946-bounded-decode-192-64-proof";
pub(super) const LTX_BOUNDED_CAMPAIGN_ACTION: &str = "bounded_campaign_entry";
pub(super) const LTX_BOUNDED_CAMPAIGN_IDENTITY: &str =
    "sc-20318-q4-768x512-f121-fps30-bounded-192-64-authoritative-v1";
pub(super) const LTX_BOUNDED_CAMPAIGN_LOGICAL_CASE_ID: &str = "implan-964db61ed3789af6386b";
pub(super) const LTX_BOUNDED_CAMPAIGN_FIXTURE: &str =
    "ltx-2-3-mlx-q4-768x512-f121-fps30-bounded-decode-192-64-seed18946";
pub(super) const LTX_BOUNDED_CAMPAIGN_Q8_IDENTITY: &str =
    "sc-20430-q8-768x512-f121-fps30-bounded-192-64-authoritative-v1";
pub(super) const LTX_BOUNDED_CAMPAIGN_Q8_LOGICAL_CASE_ID: &str = "implan-d47640caa0c469f2ee13";
pub(super) const LTX_BOUNDED_CAMPAIGN_Q8_FIXTURE: &str =
    "ltx-2-3-mlx-q8-768x512-f121-fps30-bounded-decode-192-64-seed18946";
pub(super) const LTX_BOUNDED_CAMPAIGN_BF16_IDENTITY: &str =
    "sc-20430-bf16-768x512-f121-fps30-bounded-192-64-authoritative-v1";
pub(super) const LTX_BOUNDED_CAMPAIGN_BF16_LOGICAL_CASE_ID: &str = "implan-b3926164bf6bfbee98e1";
pub(super) const LTX_BOUNDED_CAMPAIGN_BF16_FIXTURE: &str =
    "ltx-2-3-mlx-bf16-768x512-f121-fps30-bounded-decode-192-64-seed18946";
pub(super) const LTX_CANARY_ARTIFACT_REVISION: &str = "01df27d308466533aa09d251e3aebdcc627d07eb";
pub(super) const LTX_CANARY_Q4_INVENTORY_FILES: u64 = 11;
pub(super) const LTX_CANARY_Q4_INVENTORY_SHA256: &str =
    "4e811932e87bb258f642ada790525e36ef2a55959c520e755f1807caf6fa225a";
pub(super) const LTX_CANARY_Q8_INVENTORY_FILES: u64 = 11;
pub(super) const LTX_CANARY_Q8_INVENTORY_SHA256: &str =
    "bb0bb7577157a158ca39494837d64cb36ded0380ca7ee0c930fea7311f22a247";
pub(super) const LTX_CANARY_BF16_INVENTORY_FILES: u64 = 10;
pub(super) const LTX_CANARY_BF16_INVENTORY_SHA256: &str =
    "006caeaa9a8638b337cdf5a8622ce8535380b18ebaf90b36c3e2d5d15354f2a8";
pub(super) const LTX_CANARY_TEXT_ENCODER_INVENTORY_FILES: u64 = 17;
pub(super) const LTX_CANARY_TEXT_ENCODER_INVENTORY_BYTES: u64 = 26_427_894_918;
pub(super) const LTX_CANARY_TEXT_ENCODER_INVENTORY_SHA256: &str =
    "abde2d155aa8991747cc2999d40688d29a50261c080c0d51fac20357653928d7";
// The pinned mlx-gen-ltx `transformer::ONES_CACHE` retains one bf16 unit-weight Array for each
// AvDiT stream's weightless RMSNorm dimension on the current thread. The exact LTX-2.3 config is
// video 32 heads x 128 = 4096 and audio 32 x 64 = 2048. These six Ki elements intentionally
// outlive the dropped generator so production denoise can reuse them; the diagnostic canary
// accounts for this one named allocation by checked arithmetic, never by a tolerance.
pub(super) const LTX_CANARY_ONES_CACHE_IDENTITY: &str = "mlx-gen-ltx-transformer-ones-cache-av-bfloat16-v1";
pub(super) const LTX_CANARY_ONES_CACHE_VIDEO_DIMENSION: u64 = 4_096;
pub(super) const LTX_CANARY_ONES_CACHE_AUDIO_DIMENSION: u64 = 2_048;
pub(super) const BFLOAT16_BYTES_PER_ELEMENT: u64 = 2;
pub(super) const LTX_INCIDENT_FORBIDDEN: &str = "incident_forbidden";
pub(super) const LTX_ARITHMETIC_UNMEASURABLE: &str = "arithmetic_unmeasurable";
pub(super) const LTX_SAFETY_REFUSED_OPEN: &str = "safety_refused_open";
pub(super) const LTX_INCIDENT_PREDICTED_DECODE_BYTES: u64 =
    3_300_000_000 + 40 * (1280 * 704 * 305) + 300 * 384 * 384 * 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LtxCanaryProfile {
    Safety,
    ProductEnvelope,
}

impl LtxCanaryProfile {
    fn action(self) -> &'static str {
        match self {
            Self::Safety => "canary",
            Self::ProductEnvelope => "product_envelope_canary",
        }
    }

    fn width(self) -> u32 {
        match self {
            Self::Safety => LTX_CANARY_WIDTH,
            Self::ProductEnvelope => LTX_PRODUCT_CANARY_WIDTH,
        }
    }

    fn height(self) -> u32 {
        match self {
            Self::Safety => LTX_CANARY_HEIGHT,
            Self::ProductEnvelope => LTX_PRODUCT_CANARY_HEIGHT,
        }
    }

    fn frames(self) -> u32 {
        match self {
            Self::Safety => LTX_CANARY_FRAMES,
            Self::ProductEnvelope => LTX_PRODUCT_CANARY_FRAMES,
        }
    }

    fn fps(self) -> u32 {
        match self {
            Self::Safety => LTX_CANARY_FPS,
            Self::ProductEnvelope => LTX_PRODUCT_CANARY_FPS,
        }
    }

    fn fixture(self) -> &'static str {
        match self {
            Self::Safety => LTX_CANARY_FIXTURE,
            Self::ProductEnvelope => LTX_PRODUCT_CANARY_FIXTURE,
        }
    }

    fn prompt(self) -> &'static str {
        match self {
            Self::Safety => "a sunlit pine branch, static camera",
            Self::ProductEnvelope => {
                "a slow dolly through a sunlit pine forest, drifting motes of pollen, cinematic"
            }
        }
    }

    fn video_mode(self) -> Option<&'static str> {
        match self {
            Self::Safety => Some("no_audio"),
            Self::ProductEnvelope => None,
        }
    }

    fn video_mode_identity(self) -> &'static str {
        match self {
            Self::Safety => "no_audio",
            Self::ProductEnvelope => "default_av",
        }
    }

    fn completion_status(self) -> &'static str {
        match self {
            Self::Safety => "diagnostic_canary_complete",
            Self::ProductEnvelope => "diagnostic_product_envelope_canary_complete",
        }
    }

    fn identity(self) -> &'static str {
        match self {
            Self::Safety => "sc-19741-safety",
            Self::ProductEnvelope => "sc-20169-product-envelope",
        }
    }
}
/// LTX's video VAE is x32 spatial and **x8 causal temporal**, so `out_f = 1 + (t_lat - 1) * 8` and
/// the engine's `validate_request` hard-rejects any `num_frames` that is not `1 + 8k`. Latent
/// temporal depth — not raw frame count — is the physically motivated regressor for a frames-aware
/// phase curve (sc-18810), so the arm reports it alongside the raw count.
pub(super) const LTX_TEMPORAL_SCALE: u32 = 8;
/// The four constants below are copies of the `limits` block of the `ltx_2_3` entry in
/// **`config/manifests/builtin.models.jsonc`**, which is their source of truth.
///
/// This crate carries two dependencies on purpose and cannot reach `sceneworks-core`'s JSONC reader
/// to consult the manifest at test time, so the binding lives on the node side instead: `npm run
/// check` runs `the MLX LTX arm's manifest constants match the shipped ltx_2_3 limits` in
/// `scripts/platform-review-contracts.test.mjs`, which parses the manifest, parses these four
/// declarations out of this file, and re-derives [`LTX_FRAME_ENVELOPE`] from the manifest's own
/// durations x fps. Edit the manifest limits without editing these and that gate reds (sc-18808
/// review). If you rename a constant, rename it there too — the gate asserts each match rather than
/// skipping what it cannot find.
///
/// `limits.requiresDimensionsMultipleOf`, which mirrors the engine's
/// `SIZE_MULTIPLE = 2 * SPATIAL_SCALE` (stage 1 renders at half resolution, so a dimension must
/// divide by twice the 32x VAE compression).
pub(super) const LTX_DIMENSION_MULTIPLE: u32 = 64;
/// `limits.resolutions`, verbatim.
pub(super) const LTX_RESOLUTIONS: [(u32, u32); 5] =
    [(768, 512), (512, 768), (640, 640), (1280, 704), (704, 1280)];
/// `limits.durations` and `limits.fps`, verbatim. Together they span the frame envelope below.
pub(super) const LTX_DURATIONS_SECONDS: [u32; 6] = [4, 6, 8, 10, 12, 15];
pub(super) const LTX_FPS: [u32; 3] = [24, 25, 30];

pub(super) const LTX_FRAME_ENVELOPE: (u32, u32) = ltx_frame_envelope();

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct LtxClipDelta {
    maximum: f64,
    mean: f64,
    rms: f64,
}

impl LtxClipDelta {
    fn new((maximum, mean, rms): (f64, f64, f64)) -> Self {
        Self { maximum, mean, rms }
    }

    /// The SAME rule the warm repeat is judged by — [`ltx_quality_passes`], one helper, no second
    /// literal — so a recovery comparison can never be stricter than the determinism check whose
    /// envelope it borrows.
    fn passes(self) -> bool {
        ltx_quality_passes(self.maximum, self.mean, self.rms)
    }

    /// Thousandths of one 0-255 level. The record's integer measurement channel would round a
    /// sub-level delta to 0 or 1 and lose exactly the magnitude a reader needs.
    fn milli_per_255(value: f64) -> u64 {
        (value * 255.0 * 1000.0).round().max(0.0) as u64
    }
}

/// One recovery render's evidence: the clip delta against the measured clip and against the clean
/// warm control, and the phase the fault was injected at.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct LtxRecoveryEvidence {
    vs_measured: LtxClipDelta,
    vs_clean_warm: LtxClipDelta,
    /// What the recovery clip IS, not just how far it is from the reference. A delta alone cannot
    /// tell a clip that collapsed — the shape a post-fault render takes when the state it reads was
    /// released rather than rebuilt — from one that merely rendered something else.
    clip: LtxClipSummary,
}

/// A clip in its own terms: whether its first frame is a single constant value, and its mean level.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct LtxClipSummary {
    degenerate_first_frame: bool,
    mean_level: f64,
}

impl LtxClipSummary {
    fn of(frames: &[Image]) -> Self {
        let degenerate_first_frame = frames.first().is_none_or(|frame| {
            frame.pixels.is_empty() || frame.pixels.iter().all(|pixel| *pixel == frame.pixels[0])
        });
        let mut sum = 0.0_f64;
        let mut samples = 0_usize;
        for frame in frames {
            for &pixel in &frame.pixels {
                sum += f64::from(pixel) / 255.0;
                samples += 1;
            }
        }
        Self {
            degenerate_first_frame,
            mean_level: if samples == 0 {
                0.0
            } else {
                sum / samples as f64
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LtxGeometry {
    width: u32,
    height: u32,
    frames: u32,
    /// `1 + (frames - 1) / 8` — the LTX video VAE's causal temporal depth.
    latent_frames: u32,
}

#[derive(Clone, Copy)]
pub(super) struct LtxBoundedCampaignSpec {
    tier: &'static str,
    identity: &'static str,
    logical_case_id: &'static str,
    fixture: &'static str,
    inventory_files: u64,
    inventory_bytes: u64,
    inventory_sha256: &'static str,
    projection_bytes: u64,
    story: &'static str,
}

/// What the engine's OWN decode-tiling selector decides for this exact geometry.
///
/// sc-18808 recorded `bounded_decode` as "implemented but not engaged", true at the single
/// 768x512x97 geometry it captured — and the arm then hardcoded `staged_residency` for every
/// geometry. That is only safe while the sweep stays small. `budgeted_plan` engages tiling on TWO
/// independent bounds, and the claim that survives on EVERY host is one-sided — the machine-
/// independent bound is a CEILING on single-pass frames, not a prediction of where tiling starts:
///
/// * the **write bound** — `VaeTiling::LTX.writable_frame_cap(h, w) = i32::MAX / (8 * h * w)`
///   (`gen-core/src/tiling.rs:167`, `:65`, `full_res_channels: 8`). At the 0.90 MP buckets
///   (1280x704 / 704x1280) that is **297 output frames**; at the 0.39-0.41 MP buckets it is 682 /
///   655, above the declared 449-frame envelope maximum. It is a correctness bound, not a memory
///   one, so it does not move with the host.
/// * the **memory bound** — single-pass `3.3 GB + 340 B/voxel` against `get_memory_limit() * 0.85`
///   (`mlx-gen-ltx/src/pipeline.rs:218-256`, `:264-269`). This one DOES move with the host, and it
///   binds EARLIER on a smaller machine: a CI runner with a fraction of 128 GiB tiles at
///   768x512 x 97, hundreds of frames below any write cap.
///
/// So: **no host can exceed 297 single-pass output frames at 0.90 MP; smaller hosts tile earlier via
/// the memory bound.** Saying instead that tiling "engages at 298 frames on every host" is falsified
/// by this repository's own CI.
///
/// So asking the selector is the only honest way to know which rung a capture engaged, and a record
/// that claims `staged_residency` through a tiled decode is a false attestation. This calls the
/// production entry point rather than re-deriving either bound, so the arm cannot drift from the
/// engine it is measuring.
#[derive(Clone, Copy, Debug)]
pub(super) struct LtxDecodePlan {
    tiling: Option<TilingConfig>,
    writable_frame_cap: i64,
}

/// The engine's own committed decode cost model (`mlx-gen-ltx/src/pipeline.rs:218-256`), restated
/// for TEST preconditions only — never to make a production decision. Production always asks
/// `auto_tiling_budgeted_ltx`, which is the point of `LtxDecodePlan`. Three call sites derived
/// these numbers inline before; one definition means a mutation of the model moves all of them.
#[cfg(test)]
/// The engine's own committed decode cost model (`mlx-gen-ltx/src/pipeline.rs:218-256`), restated
/// for TEST preconditions only — never to make a production decision. Production always asks
/// `auto_tiling_budgeted_ltx`, which is the point of `LtxDecodePlan`. Three call sites derived
/// these numbers inline before; one definition means a mutation of the model moves all of them.
#[cfg(test)]
mod ltx_decode_cost {
    pub(super) const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    /// `auto_tiling_budgeted_ltx`'s own headroom factor, applied on top of the MLX limit it reads.
    pub(super) const SAFETY_FACTOR: f64 = 0.85;
    const FIXED_BYTES: f64 = 3.3e9;
    const ACCUMULATOR_BYTES_PER_VOXEL: f64 = 40.0;
    const SINGLE_PASS_BYTES_PER_VOXEL: f64 = 340.0;

    fn voxels(width: u32, height: u32, frames: u32) -> f64 {
        f64::from(width) * f64::from(height) * f64::from(frames)
    }

    /// The full-output accumulators, which hold the assembled video and therefore cost the same at
    /// EVERY tiling. Below this the engine refuses outright; no tile size buys it back.
    pub(super) fn accumulator_floor_gib(width: u32, height: u32, frames: u32) -> f64 {
        (FIXED_BYTES + ACCUMULATOR_BYTES_PER_VOXEL * voxels(width, height, frames)) / GIB
    }

    /// One untiled decode pass.
    pub(super) fn single_pass_gib(width: u32, height: u32, frames: u32) -> f64 {
        (FIXED_BYTES + SINGLE_PASS_BYTES_PER_VOXEL * voxels(width, height, frames)) / GIB
    }
}

/// The geometry every `run_ltx` test drives (`ltx_request_json(768, 512, 97)`). It is named here
/// because an injected budget's blast radius reaches it — see `LTX_MEMORY_LIMIT_LOCK`.
#[cfg(test)]
pub(super) const LTX_UNLOCKED_SMOKE_GEOMETRY: (u32, u32, u32) = (768, 512, 97);

/// Serialises every adapter-owned MLX-global memory-limit swap. Production uses it for the one
/// diagnostic canary; tests use it for injected selector budgets and restoration assertions.
///
/// **What it guarantees:** two *lock takers* never overlap. No injected-budget resolve observes
/// another's budget, and each restore pairs with its own swap.
///
/// 🔴 **What it does NOT guarantee:** that no future valid `run_ltx` test can observe an injected
/// budget. The MLX memory limit is process-GLOBAL, and production decode-plan resolution cannot
/// take this test-only lock. Cheap malformed-plan tests are deliberately ordered before that
/// selector and one holds an injected tiling budget while asserting the ordering, but any future
/// test that reaches physical resolution must either accept the host-dependent result or take this
/// lock around its own observation. Production `run_ltx` does not mutate the limit and therefore
/// does not take this lock; the diagnostic canary holds it for its whole process-global swap.
///
/// Those tests are safe only because every injected budget leaves `LTX_UNLOCKED_SMOKE_GEOMETRY`'s
/// full-output accumulators affordable — 4.49 GiB against a lowest safe budget of 6.8 GiB, a 1.51x
/// margin that nothing used to assert. `LtxInjectedBudget::install` asserts it on **every**
/// injection, so a new row below the floor fails loudly at its own injection site instead of
/// turning an unrelated test into an intermittent failure carrying the wrong message. That covers
/// future `run_ltx` call sites too, which taking the lock at today's four would not.
pub(super) static LTX_MEMORY_LIMIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// An injected MLX memory limit, installed for as long as this value lives.
///
/// RAII rather than a restore statement because `auto_tiling_budgeted_ltx` can panic: on that path
/// a trailing `set_memory_limit(previous)` never runs, and the injected limit leaks to every later
/// test in the process. `unwrap_or_else(PoisonError::into_inner)` then deliberately ignores the
/// poisoning, so the leak would have had no signal at all.
#[cfg(test)]
pub(super) struct LtxInjectedBudget {
    previous: usize,
    _guard: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl LtxInjectedBudget {
    fn install(budget_gib: f64) -> Self {
        let (width, height, frames) = LTX_UNLOCKED_SMOKE_GEOMETRY;
        let floor = ltx_decode_cost::accumulator_floor_gib(width, height, frames);
        let safe = budget_gib * ltx_decode_cost::SAFETY_FACTOR;
        assert!(
            safe > floor,
            "an injected budget of {budget_gib} GiB leaves {safe:.2} GiB safe, at or below the \
             {floor:.2} GiB accumulator floor of the {width}x{height} x {frames} smoke geometry. \
             `run_ltx` reads the process-global MLX limit WITHOUT LTX_MEMORY_LIMIT_LOCK, so a \
             concurrently running `run_ltx` refusal test would be refused by the engine and fail \
             carrying the wrong message. Raise the budget, or take this lock around every \
             `run_ltx` call site."
        );
        let guard = LTX_MEMORY_LIMIT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous =
            mlx_rs::memory::set_memory_limit((budget_gib * ltx_decode_cost::GIB) as usize);
        Self {
            previous,
            _guard: guard,
        }
    }
}

#[cfg(test)]
impl Drop for LtxInjectedBudget {
    fn drop(&mut self) {
        mlx_rs::memory::set_memory_limit(self.previous);
    }
}

/// Process-global MLX limits for the one diagnostic LTX canary.
///
/// `set_memory_limit` is soft backpressure, not a sandbox; the external phys-footprint watchdog is
/// still mandatory. Setting the wired limit as well prevents MLX from pinning more unified memory
/// than the same evidence-derived ceiling. The device clamp mirrors the worker's production policy:
/// MLX's untouched memory limit is 1.5x the device wired ceiling, and asking `set_wired_limit` for
/// more than that ceiling terminates the process.
pub(super) struct LtxCanaryLimits {
    _guard: std::sync::MutexGuard<'static, ()>,
    previous_memory: usize,
    previous_wired: usize,
    wired: usize,
    restored: bool,
}

impl LtxCanaryLimits {
    fn install() -> Result<Self, String> {
        let guard = LTX_MEMORY_LIMIT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let requested = usize::try_from(LTX_CANARY_MAX_FOOTPRINT_BYTES)
            .map_err(|_| "LTX canary footprint ceiling does not fit usize".to_owned())?;
        let untouched_memory_limit = get_memory_limit();
        let wired = ltx_canary_wired_limit(requested, untouched_memory_limit);
        if wired == 0 {
            return Err("LTX canary could not derive a non-zero device wired ceiling".to_owned());
        }
        let previous_memory = set_memory_limit(requested);
        let previous_wired = set_wired_limit(wired);
        Ok(Self {
            _guard: guard,
            previous_memory,
            previous_wired,
            wired,
            restored: false,
        })
    }

    fn restore(&mut self) {
        if self.restored {
            return;
        }
        set_wired_limit(self.previous_wired);
        set_memory_limit(self.previous_memory);
        self.restored = true;
    }
}

impl Drop for LtxCanaryLimits {
    fn drop(&mut self) {
        self.restore();
    }
}

impl LtxDecodePlan {
    #[cfg(test)]
    fn resolve(geometry: LtxGeometry) -> Result<Self, String> {
        Self::resolve_against_live_budget(geometry)
    }

    fn resolve_against_live_budget(geometry: LtxGeometry) -> Result<Self, String> {
        let (height, width, frames) = Self::i32_geometry(geometry)?;
        // Argument order mirrors the production call site (`pipeline.rs:168`), which passes
        // (out_h, out_w, out_f) — NOT the (out_w, out_h, out_f) spelling one of that crate's own
        // sweep tests uses. At a non-square bucket the two disagree, so this is load-bearing.
        let tiling = runtime_macos::converters::ltx::pipeline::auto_tiling_budgeted_ltx(
            height, width, frames,
        )
        .map_err(|error| Self::budget_refusal(geometry, &error.to_string()))?;
        Ok(Self {
            tiling,
            writable_frame_cap: VaeTiling::LTX.writable_frame_cap(height, width),
        })
    }

    /// Resolve the decode path that the provider will physically execute. An explicit bounded
    /// selection always routes through `decode_tiled`; the ordinary staged carrier leaves the
    /// provider to its live-budget auto selector, which may still tile on a constrained host.
    fn resolve_for_selection(
        selection: &MemorySelection,
        geometry: LtxGeometry,
    ) -> Result<Self, String> {
        if selection.strategy == MemoryStrategy::BoundedDecode {
            let tile_px = selection.parameters.decode_tile_edge.ok_or_else(|| {
                "bounded LTX decode is missing its selected spatial tile edge".to_owned()
            })?;
            let overlap_px = selection.parameters.decode_overlap.ok_or_else(|| {
                "bounded LTX decode is missing its selected spatial overlap".to_owned()
            })?;
            let (height, width, _) = Self::i32_geometry(geometry)?;
            return Ok(Self {
                tiling: Some(TilingConfig {
                    spatial: Some(SpatialTiling {
                        tile_px: i32::try_from(tile_px)
                            .map_err(|_| "LTX decode tile edge must fit i32".to_owned())?,
                        overlap_px: i32::try_from(overlap_px)
                            .map_err(|_| "LTX decode overlap must fit i32".to_owned())?,
                    }),
                    temporal: None,
                }),
                writable_frame_cap: VaeTiling::LTX.writable_frame_cap(height, width),
            });
        }
        Self::resolve_against_live_budget(geometry)
    }

    /// A campaign row may only attest the strategy it physically executes. In particular, a
    /// staged/single-pass row on a smaller host must fail closed when the provider auto-tiler
    /// engages; relabeling that render after the fact would violate the frozen plan selector.
    fn validate_selected_strategy(self, selection: &MemorySelection) -> Result<(), String> {
        let requested_tiling = selection.strategy == MemoryStrategy::BoundedDecode;
        if self.tiling.is_some() != requested_tiling {
            return Err(format!(
                "planned LTX strategy {:?} does not match the physical decode path {:?}; this host auto-selected bounded decode, so the staged single-pass row is not capturable here",
                selection.strategy,
                self.rung(),
            ));
        }
        Ok(())
    }

    fn lifecycle_fault_phase(self) -> MemoryPhase {
        if self.tiling.is_some() {
            MemoryPhase::Decode
        } else {
            MemoryPhase::Denoise
        }
    }

    fn tiling_engaged(self) -> bool {
        self.tiling.is_some()
    }

    /// The same production selector, resolved against an INJECTED memory budget instead of this
    /// machine's.
    ///
    /// `budget_gib` is the MLX memory limit the selector sees; `auto_tiling_budgeted_ltx` applies
    /// its own 0.85 safety factor on top, exactly as it does in production. The pinned crate exposes
    /// no budget-taking entry point (`plan_ltx_tiling` is private), so the budget is injected by
    /// swapping `mlx_rs::memory::set_memory_limit` around the production call and restoring the
    /// previous value — the ONE production selector still decides both bounds, rather than this arm
    /// re-deriving either of them from copied constants.
    ///
    /// Test-only, and the reason it exists: `resolve` is host-dependent by construction, so an
    /// assertion about WHERE tiling engages is otherwise either machine-specific or silently skipped
    /// on the machine (CI) where it most needs to run.
    #[cfg(test)]
    fn resolve_with_budget(geometry: LtxGeometry, budget_gib: f64) -> Result<Self, String> {
        let (height, width, frames) = Self::i32_geometry(geometry)?;
        let planned = {
            // Installed for this call only, and restored on the unwind path as well as the normal
            // one — `auto_tiling_budgeted_ltx` panicking must not leak the budget to later tests.
            let _budget = LtxInjectedBudget::install(budget_gib);
            runtime_macos::converters::ltx::pipeline::auto_tiling_budgeted_ltx(
                height, width, frames,
            )
        };
        Ok(Self {
            tiling: planned.map_err(|error| Self::budget_refusal(geometry, &error.to_string()))?,
            writable_frame_cap: VaeTiling::LTX.writable_frame_cap(height, width),
        })
    }

    fn i32_geometry(geometry: LtxGeometry) -> Result<(i32, i32, i32), String> {
        Ok((
            i32::try_from(geometry.height).map_err(|_| "LTX height must fit i32".to_owned())?,
            i32::try_from(geometry.width).map_err(|_| "LTX width must fit i32".to_owned())?,
            i32::try_from(geometry.frames).map_err(|_| "LTX frames must fit i32".to_owned())?,
        ))
    }

    fn budget_refusal(geometry: LtxGeometry, error: &str) -> String {
        format!(
            "the pinned MLX LTX-2.3 decode budget refuses {}x{} x {} frames before any render: \
             {error}",
            geometry.width, geometry.height, geometry.frames
        )
    }

    fn rung(self) -> &'static str {
        if self.tiling.is_some() {
            "bounded_decode"
        } else {
            "staged_residency"
        }
    }

    #[cfg(test)]
    fn engaged_rungs(self) -> Vec<&'static str> {
        let mut rungs = vec!["resident", "staged_residency"];
        if self.tiling.is_some() {
            rungs.push("bounded_decode");
        }
        rungs
    }

    /// The selected spatial tile edge in OUTPUT pixels, or 0 when that axis is not tiled. Reported
    /// so a rung-2 record says which plan produced its decode peak, not merely that one was chosen.
    fn spatial_tile_px(self) -> u64 {
        self.tiling
            .and_then(|config| config.spatial)
            .map_or(0, |spatial| u64::from(spatial.tile_px.max(0) as u32))
    }

    /// The selected temporal tile length in OUTPUT frames, or 0 when that axis is not tiled.
    #[cfg(test)]
    fn temporal_tile_frames(self) -> u64 {
        self.tiling
            .and_then(|config| config.temporal)
            .map_or(0, |temporal| u64::from(temporal.tile_frames.max(0) as u32))
    }

    fn spatial_overlap_px(self) -> u64 {
        self.tiling
            .and_then(|config| config.spatial)
            .map_or(0, |spatial| u64::from(spatial.overlap_px.max(0) as u32))
    }

    /// Count physical spatial decode tiles from the same shared plan geometry the provider executes.
    /// A configured tiling object alone is insufficient evidence: a carrier smaller than its tile
    /// edge can still produce a one-tile plan.
    fn spatial_tile_count(self, geometry: LtxGeometry) -> Result<u64, String> {
        let Some(config) = self.tiling else {
            return Ok(1);
        };
        let spatial_scale = u32::try_from(VaeTiling::LTX.spatial_scale)
            .map_err(|_| "LTX spatial scale must fit u32".to_owned())?;
        let latent_height = i32::try_from(geometry.height / spatial_scale)
            .map_err(|_| "LTX latent height must fit i32".to_owned())?;
        let latent_width = i32::try_from(geometry.width / spatial_scale)
            .map_err(|_| "LTX latent width must fit i32".to_owned())?;
        let latent_frames = i32::try_from(geometry.latent_frames)
            .map_err(|_| "LTX latent frames must fit i32".to_owned())?;
        let plan = config.plan(VaeTiling::LTX, latent_frames, latent_height, latent_width);
        [plan.h.len(), plan.w.len()]
            .into_iter()
            .try_fold(1_u64, |count, axis| {
                count
                    .checked_mul(
                        u64::try_from(axis)
                            .map_err(|_| "LTX decode tile-axis count must fit u64".to_owned())?,
                    )
                    .ok_or_else(|| "LTX decode tile-count arithmetic overflowed".to_owned())
            })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DiagnosticAudioIdentity {
    pub(super) samples: u64,
    pub(super) sample_rate: u32,
    pub(super) channels: u16,
}

/// What the ordinary LTX-2.3 capture projects and presents to the production admission before the
/// load, so a refusal names the same figures the worker's gate would.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LtxOrdinaryProjection {
    /// The worker's floor WEIGHTS term for the planned composition
    /// (`mlx_fit_gate::floor_weights_bytes`, sc-18096), from the contract's own asset facts.
    weights_bytes: u64,
    /// The engine's conservative single-pass VAE decode working set for this geometry
    /// (`mlx_gen_ltx::conservative_video_decode_memory_profile`), the same profile the worker's
    /// `packaged_video_decode_profile` resolves for a non-bounded MLX candidate.
    decode_working_set_bytes: u64,
    /// The peak presented as `predicted_peak_bytes`, exactly the worker's
    /// `profiled_floor_phase_peaks`: the larger of the generic floor (weights +
    /// [`LTX_GENERIC_HEADROOM_BYTES`], `floor_phase_peaks`) and the profile composed onto the
    /// weights (`VideoDecodeMemoryProfile::checked_composed_peak`). The generic allowance remains
    /// a lower bound: a decode-only profile cannot prove that conditioning or denoise need less.
    predicted_peak_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct LtxLifecycleMetrics {
    clean_warm_peak: u64,
    clean_post_cleanup: AllocatorState,
    maximum_error: f64,
    mean_error: f64,
    rms_error: f64,
    max_fault_post_cleanup: AllocatorState,
    max_recovery_peak: u64,
    max_recovery_post_cleanup: AllocatorState,
    /// Recorded, not refused — see [`ltx_lifecycle_blockers`].
    cancel_recovery: LtxRecoveryEvidence,
    error_recovery: LtxRecoveryEvidence,
    /// The measured clip in its own terms, so a recovery summary has something to be read against.
    measured_clip: LtxClipSummary,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct LtxLifecycleInput {
    geometry: LtxGeometry,
    fps: u32,
    seed: u64,
    fault_phase: MemoryPhase,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct LtxBoundedWarmMetrics {
    conditioning: PhaseMemory,
    denoise: PhaseMemory,
    decode: PhaseMemory,
    maximum_error: f64,
    mean_error: f64,
    rms_error: f64,
    audio: DiagnosticAudioIdentity,
}

#[derive(Debug)]
pub(super) struct LtxCanaryWatchdogAttestation {
    max_footprint_bytes: u64,
    max_runtime_seconds: f64,
    host_memory_bytes: u64,
    min_initial_memory_free_bytes: u64,
    min_memory_free_bytes: u64,
    nonce: String,
    stream: Option<UnixStream>,
}

pub(super) struct LtxCanaryWatchdogLease {
    writer: UnixStream,
    completion: std::sync::mpsc::Receiver<Result<(), String>>,
    phase_acknowledgements: std::sync::mpsc::Receiver<Result<(usize, String), String>>,
    nonce: String,
    phase_sequence: usize,
    expected_phases: &'static [&'static str],
}

pub(super) trait LtxCampaignPhaseSink {
    fn mark(&mut self, name: &'static str) -> Result<(), String>;
}

pub(super) struct NoLtxCampaignPhases;

impl LtxCampaignPhaseSink for NoLtxCampaignPhases {
    fn mark(&mut self, _name: &'static str) -> Result<(), String> {
        Ok(())
    }
}

impl LtxCanaryWatchdogAttestation {
    fn start_lease(&mut self) -> Result<LtxCanaryWatchdogLease, String> {
        self.start_lease_for(&LTX_PROVIDER_PHASE_NAMES)
    }

    fn start_lease_for(
        &mut self,
        expected_phases: &'static [&'static str],
    ) -> Result<LtxCanaryWatchdogLease, String> {
        let stream = self
            .stream
            .take()
            .ok_or_else(|| "LTX safety canary watchdog lease was already consumed".to_owned())?;
        let mut reader = stream
            .try_clone()
            .map_err(|error| format!("clone LTX watchdog lease socket: {error}"))?;
        reader
            .set_read_timeout(Some(Duration::from_secs(2)))
            .map_err(|error| format!("configure LTX watchdog lease reader: {error}"))?;
        let expected = self.nonce.clone();
        let (sender, completion) = std::sync::mpsc::sync_channel(1);
        let (phase_sender, phase_acknowledgements) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            let result = loop {
                match read_watchdog_line(&mut reader) {
                    Ok(line) if line == format!("PING {expected}") => continue,
                    Ok(line) if line.starts_with(&format!("PHASE_ACK {expected} ")) => {
                        let fields = line.split_whitespace().collect::<Vec<_>>();
                        let acknowledgement = if fields.len() == 4 {
                            fields[2]
                                .parse::<usize>()
                                .map(|sequence| (sequence, fields[3].to_owned()))
                                .map_err(|_| {
                                    "SC-20216 watchdog returned a malformed phase acknowledgement"
                                        .to_owned()
                                })
                        } else {
                            Err(
                                "SC-20216 watchdog returned a malformed phase acknowledgement"
                                    .to_owned(),
                            )
                        };
                        if phase_sender.send(acknowledgement).is_err() {
                            break Err(
                                "SC-20216 phase acknowledgement receiver disappeared".to_owned()
                            );
                        }
                    }
                    Ok(line) if line == format!("BYE {expected}") => break Ok(()),
                    Ok(_) => {
                        break Err(
                            "LTX safety canary watchdog returned an invalid lease message"
                                .to_owned(),
                        )
                    }
                    Err(error) => break Err(error),
                }
            };
            if result.is_err() {
                // Loss of the monitor after GO must terminate the adapter while weights may be
                // resident. Returning to the unguarded render would repeat the incident class.
                std::process::abort();
            }
            let _ = sender.send(result);
        });
        Ok(LtxCanaryWatchdogLease {
            writer: stream,
            completion,
            phase_acknowledgements,
            nonce: self.nonce.clone(),
            phase_sequence: 0,
            expected_phases,
        })
    }
}

impl LtxCanaryWatchdogLease {
    fn complete(mut self) -> Result<(), String> {
        if self.phase_sequence != 0 && self.phase_sequence != self.expected_phases.len() {
            return Err(format!(
                "SC-20216 provider phase sequence completed at {} of {}",
                self.phase_sequence,
                self.expected_phases.len()
            ));
        }
        self.writer
            .write_all(format!("DONE {}\n", self.nonce).as_bytes())
            .map_err(|error| format!("complete LTX canary watchdog lease: {error}"))?;
        self.completion
            .recv_timeout(Duration::from_secs(2))
            .map_err(|error| {
                format!("wait for LTX canary watchdog completion release: {error}")
            })??;
        Ok(())
    }
}

impl LtxCampaignPhaseSink for LtxCanaryWatchdogLease {
    fn mark(&mut self, name: &'static str) -> Result<(), String> {
        let expected = self
            .expected_phases
            .get(self.phase_sequence)
            .ok_or_else(|| {
                "SC-20216 provider phase sequence exceeded its exact bound".to_owned()
            })?;
        if name != *expected {
            return Err(format!(
                "SC-20216 provider phase reordered: expected {expected}, got {name}"
            ));
        }
        let sequence = self.phase_sequence + 1;
        self.writer
            .write_all(format!("PHASE {} {sequence} {name}\n", self.nonce).as_bytes())
            .map_err(|error| format!("report SC-20216 provider phase {name}: {error}"))?;
        wait_for_ltx_phase_acknowledgement(
            &self.phase_acknowledgements,
            sequence,
            name,
            Duration::from_secs(2),
        )?;
        self.phase_sequence = sequence;
        Ok(())
    }
}

/// The `mlx:ltx_2_3` SC-18946 arm. SC-19109 moved strategy ownership into the provider: this path
/// reads the exact registry contract, proves the loaded generator exposes the same contract, drives
/// the selected request scope, and executes every runtime-complete admission/lifecycle scenario.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LtxRunAdmission {
    Ordinary,
    CampaignEntry,
    BoundedCampaignEntry,
}
