//! The worker half of the video memory gate (sc-18814, epic 18803).
//!
//! `sceneworks_core::video_request` owns the video admission POLICY — which family is routed on
//! which lane, which geometries have to be graded, what a refusal says. It cannot own the
//! SELECTION, because `sceneworks-core` deliberately carries no gen-core dependency and the
//! ladder selector (`crate::memory_strategy::select_strategy`) is gen-core-typed. This module is
//! the bridge: it implements core's [`VideoStrategySelector`] seam by building candidates from
//! the loaded provider's own [`MemoryProviderContract`] and calling that one shared selector.
//!
//! **Epic decision 3 stands** (sc-18814, reaffirmed at activity-19060): the video gate is
//! `video_request.rs`, not a unified `mlx_fit_gate`. Ordering, first-fit and margin grading are
//! not re-implemented here — `select_strategy` does all three, exactly as it does for
//! `mlx_fit_gate` (the MLX image lane) and `candle_memory_strategy` (the candle image lane).
//!
//! **Request selection is evidence-gated; prediction is exact-or-floor.** The request entry point
//! first requires a full curve match across catalog/provider/lane/tier/mode/reference shape and
//! count/output FPS/overlay/rung/load-shape/ABI/fingerprint/decode-regime — never the provider's
//! compile closure (sc-22738): a curve fitted under a closure that has since moved matches and
//! prices exactly as a fresh fit would, and the same holds for a measured anchor or a measured
//! lower bound. Currency is a re-capture signal for the probe tooling only. A candidate
//! whose identity matches a packaged fitted curve then uses
//! its three residual-bounded affine cross laws
//! (`fixed + perMpx*mpx + perMpxFrame*mpx*frames + maxResidual`). The internal selector retains
//! a floor for legacy load-time/sequential behavior and focused candidate tests, but it is never
//! request-scoped evidence. A request mismatch — including geometry outside the measured
//! area-by-voxel hull — keeps direct generation and receives no memory context. The floor remains
//! the established
//! [`crate::mlx_fit_gate::estimate_floor_weights_bytes`] plus activation-headroom lower bound,
//! strengthened when the selected provider exports a larger decode working-set profile. Requested
//! rows key `gen_core::MemoryGeometry` to the real clip length; synthetic cap rows key it to the cap
//! they evaluate. The eventual provider run context still receives the actual request geometry,
//! and the image lane remains untouched at one frame.

#[path = "video_admission/wan_vace.rs"]
mod wan_vace;
pub(crate) use wan_vace::*;

// Only the native lanes (and tests) seal or price SCAIL-2 carriers.
#[cfg(any(native_lane, test))]
#[path = "video_admission/scail2.rs"]
mod scail2;
#[cfg(any(native_lane, test))]
pub(crate) use scail2::*;

use gen_core::tiling::VideoDecodeMemoryProfile;
// Request/component pricing on `NativeAllocationFacts` moved into gen-core-h3 (inference sc-27316)
// as an extension trait.
use gen_core::{
    Conditioning, MemoryBackend, MemoryBudget, MemoryCacheState, MemoryGeometry, MemoryNumericTier,
    MemoryProviderContract, MemoryRunContext, MemorySelection, MemoryStrategy, OffloadPolicy,
};
use gen_core_h3::h3_memory::NativeAllocationFactsExt;
use sceneworks_core::memory_calibration::{Ltx25Decoder, Ltx25TransformerVariant, StrategyRung};
use sceneworks_core::video_memory_curves::{
    VideoCurveBackend, VideoCurveDecodePass, VideoCurveGeometry, VideoCurveLoadShape,
    VideoCurveQuery, VideoMemoryCurveBundle,
};
use sceneworks_core::video_request::{
    VideoAdmissionGeometry, VideoDecodePass, VideoLane, VideoRungSelection, VideoStrategySelector,
};
use sha2::Digest;

use crate::memory_strategy::{
    AnchorDerivationLane, Budget, Candidate, CandidateBasis, RequestScope, Selection,
};

fn backend_axis(lane: VideoLane) -> &'static str {
    match lane {
        VideoLane::Mlx => "mlx",
        VideoLane::Candle => "candle",
    }
}

/// Seal one ordered image list into the evidence axis (native shapes) and the byte seal.
fn seal_images(role: &str, images: &[gen_core::Image], seal: &mut sha2::Sha256) -> String {
    seal.update((role.len() as u64).to_le_bytes());
    seal.update(role.as_bytes());
    let shapes = images
        .iter()
        .enumerate()
        .map(|(ordinal, image)| {
            seal.update((ordinal as u32).to_le_bytes());
            seal.update(image.width.to_le_bytes());
            seal.update(image.height.to_le_bytes());
            seal.update(&image.pixels);
            format!("{ordinal}:{}x{}", image.width, image.height)
        })
        .collect::<Vec<_>>()
        .join(",");
    format!("{role}-{}:{shapes}", images.len())
}

/// Content-independent overlay identity used for fitted video-curve lookup. Request byte seals are
/// deliberately excluded; all other axes remain exact.
fn video_curve_overlay(overlay: Option<&str>) -> Option<String> {
    let axes = overlay?
        .split('+')
        .filter(|axis| {
            !axis.starts_with(WAN_VACE_REPLACE_SEAL_DOMAIN)
                && !axis.starts_with("scail2-carrier-request-seal-v1-")
                && !axis.starts_with("scail2-carrier-request-seal-v2-")
        })
        .collect::<Vec<_>>();
    (!axes.is_empty()).then(|| axes.join("+"))
}

/// Test-only view of [`video_curve_overlay`], so the sealed-carrier tests can assert that curve
/// lookup strips exactly the request seal and keeps every evidence axis.
#[cfg(test)]
pub(crate) fn video_curve_overlay_for_test(overlay: Option<&str>) -> Option<String> {
    video_curve_overlay(overlay)
}

type VideoDecodeProfileResolver = fn(
    VideoLane,
    &str,
    VideoAdmissionGeometry,
    MemorySelection,
) -> Result<Option<ResolvedVideoDecodeProfile>, String>;

/// What a request's conditioning VAE encode costs (sc-20686, epic E8; sc-20688). "Encodes nothing"
/// and "encodes, but the provider publishes no calibrated cost" are different answers: the second
/// must never be admitted as free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VideoEncodeProfile {
    /// The request VAE-encodes nothing before denoise.
    Nothing,
    /// The provider's calibrated conservative encode working set.
    #[cfg(any(test, target_os = "macos"))]
    Calibrated(VideoDecodeMemoryProfile),
    /// The request encodes conditioning the provider publishes no calibrated encode cost for
    /// (LTX on MLX, every CUDA provider): priced at the provider's conservative single-pass VAE
    /// working set for the frames it encodes instead.
    UncalibratedConservative(VideoDecodeMemoryProfile),
    /// The provider's typed native request workspace bound prices this actual encode carrier
    /// in `native_quant_phase_floor`, rather than fabricating a measured encoder profile.
    NativeWorkspaceBound,
}

/// The conditioning a request VAE-encodes before denoise, as the admission identity names it. What
/// an uncalibrated encode covers is keyed on `(provider, mode)` ([`uncalibrated_encode_pass`]), never
/// on the carrier-shape label, which names evidence identity rather than what the engine encodes.
#[derive(Clone, Copy, Debug)]
struct VideoEncodeRequest<'a> {
    mode: &'a str,
    reference_count: u32,
    native_conditioning_bound: bool,
}

/// Resolves the request's conditioning VAE-encode cost for one graded candidate: `(lane, provider,
/// conditioning, geometry, selection)`. `Err` when the request encodes conditioning that has
/// neither a calibrated encode cost nor a conservative profile to stand in for it: admission fails
/// closed.
type VideoEncodeProfileResolver = fn(
    VideoLane,
    &str,
    VideoEncodeRequest<'_>,
    VideoAdmissionGeometry,
    MemorySelection,
) -> Result<VideoEncodeProfile, String>;

fn no_video_encode_profile(
    _lane: VideoLane,
    _provider_id: &str,
    _request: VideoEncodeRequest<'_>,
    _geometry: VideoAdmissionGeometry,
    _selection: MemorySelection,
) -> Result<VideoEncodeProfile, String> {
    Ok(VideoEncodeProfile::Nothing)
}

/// What the provider's own encode calibration says about a request. Only the MLX bundle
/// calibrates encoders, so other builds construct `Uncalibrated` alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProviderEncodeAnswer {
    /// The provider calibrates its encoder, and this request's encode costs this much.
    #[cfg(any(test, target_os = "macos"))]
    Profile(VideoDecodeMemoryProfile),
    /// The provider calibrates its encoder, and this request encodes nothing. A calibrated
    /// provider's own "nothing" is never second-guessed.
    #[cfg(any(test, target_os = "macos"))]
    EncodesNothing,
    /// The provider publishes no encode calibration at all (LTX on MLX, every CUDA provider).
    Uncalibrated,
}

/// Whether a request VAE-encodes conditioning before denoise: any reference input, or any mode
/// other than plain text-to-video. Consulted only for a provider without encode calibration.
#[cfg(any(test, native_lane))]
fn request_encodes_conditioning(request: VideoEncodeRequest<'_>) -> bool {
    request.reference_count > 0 || request.mode != "text_to_video"
}

/// What one VAE-encode pass of a provider's conditioning covers: a single still, or a clip as long
/// as the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(any(test, native_lane))]
enum EncodePass {
    /// Every conditioning input is a still, VAE-encoded one at a time: one frame.
    Still,
    /// The largest pass is a conditioning clip of the output length (`frames`).
    Clip,
}

/// The largest single VAE-encode pass each `(provider, mode)` runs before denoise, read off the
/// engines at the pinned inference rev (41c560b73). Every engine encodes its conditioning one
/// carrier per `encode` call, so the working set is the largest pass, not the sum (the MLX
/// calibration prices it the same way: `mlx-gen-wan/src/lib.rs:468`). Clip carriers are extracted
/// at the output length (`wan_frame_count`), so a clip pass is `frames`.
///
/// | provider | mode | pass | engine source |
/// | --- | --- | --- | --- |
/// | `ltx_2_3[_distilled]`, `ltx_2_5[_distilled]` | `image_to_video`, `first_last_frame` | 1 | candle-gen-ltx/src/lib.rs:834-850 (`encode_image`, one still per call from `build_keyframes` :856); mlx-gen-ltx/src/model.rs:1811, :1970-1979 |
/// | `ltx_2_3[_distilled]`, `ltx_2_5[_distilled]` | `extend_clip`, `video_bridge`, `replace_person` | F | candle-gen-ltx/src/lib.rs:912-955 (`build_clips`); mlx-gen-ltx/src/model.rs:1873-1949 |
/// | `wan2_2_ti2v_5b` | `image_to_video`, `first_last_frame`, `extend_clip`, `video_bridge` | 1 | candle-gen-wan/src/lib.rs:463-488 (`prepare_ti2v`: each Reference/Keyframe still alone); mlx-gen-wan/src/lib.rs:513 |
/// | `wan2_2_i2v_14b` | `image_to_video` | F | candle-gen-wan/src/wan14b.rs:437-457 (`build_i2v_y`: `[image, zeros…]` F-frame clip); mlx-gen-wan/src/lib.rs:514 |
/// | `wan_vace`, `wan2_2_vace_fun_14b` | `extend_clip`, `video_bridge`, `replace_person` | F | candle-gen-wan/src/vace.rs:506-519 (`prepare_video_latents`: F-frame ControlClip inactive/reactive halves, then reference stills); mlx-gen-wan/src/lib.rs:514 |
/// | `scail2_14b` | `animate_character`, `replace_person` | F | candle-gen-scail2/src/generate.rs:460 (driving clip, per segment of at most F) |
///
/// A `(provider, mode)` this table does not name is priced as the full clip: an unknown encode is
/// never assumed to be a still.
#[cfg(any(test, native_lane))]
fn uncalibrated_encode_pass(provider_id: &str, mode: &str) -> EncodePass {
    use EncodePass::{Clip, Still};
    match (provider_id, mode) {
        (
            "ltx_2_3" | "ltx_2_3_distilled" | "ltx_2_5" | "ltx_2_5_distilled",
            "image_to_video" | "first_last_frame",
        ) => Still,
        (
            "ltx_2_3" | "ltx_2_3_distilled" | "ltx_2_5" | "ltx_2_5_distilled",
            "extend_clip" | "video_bridge" | "replace_person",
        ) => Clip,
        (
            "wan2_2_ti2v_5b",
            "image_to_video" | "first_last_frame" | "extend_clip" | "video_bridge",
        ) => Still,
        ("wan2_2_i2v_14b", "image_to_video") => Clip,
        ("wan_vace" | "wan2_2_vace_fun_14b", "extend_clip" | "video_bridge" | "replace_person") => {
            Clip
        }
        ("scail2_14b", "animate_character" | "replace_person") => Clip,
        // Not in the table: price the full clip, never a still.
        _ => Clip,
    }
}

/// The frames the largest uncalibrated encode pass VAE-encodes ([`uncalibrated_encode_pass`]).
#[cfg(any(test, native_lane))]
fn uncalibrated_encode_frames(provider_id: &str, mode: &str, frames: u32) -> u32 {
    match uncalibrated_encode_pass(provider_id, mode) {
        EncodePass::Still => 1,
        EncodePass::Clip => frames.max(1),
    }
}

/// Classify the provider's encode answer for one graded candidate (sc-20686, sc-20688):
///
/// * a calibrated profile, or a calibrated provider's "nothing", is taken as is;
/// * an uncalibrated provider's request that encodes nothing is nothing;
/// * otherwise the encode is priced at the provider's conservative single-pass VAE profile for
///   the frames its largest encode pass covers ([`uncalibrated_encode_frames`]), or refused
///   without one. This holds on every rung: bounded decode tiles the decode, never the
///   conditioning encode, so a bounded-decode candidate runs the same full encode.
#[cfg(any(test, native_lane))]
fn classify_video_encode_profile(
    provider_id: &str,
    request: VideoEncodeRequest<'_>,
    frames: u32,
    answer: ProviderEncodeAnswer,
    conservative: impl FnOnce(u32) -> Option<VideoDecodeMemoryProfile>,
) -> Result<VideoEncodeProfile, String> {
    #[cfg(any(test, target_os = "macos"))]
    match answer {
        #[cfg(any(test, target_os = "macos"))]
        ProviderEncodeAnswer::Profile(profile) => {
            return Ok(VideoEncodeProfile::Calibrated(profile))
        }
        #[cfg(any(test, target_os = "macos"))]
        ProviderEncodeAnswer::EncodesNothing => return Ok(VideoEncodeProfile::Nothing),
        ProviderEncodeAnswer::Uncalibrated => {}
    }
    #[cfg(not(any(test, target_os = "macos")))]
    let _ = answer;
    if !request_encodes_conditioning(request) {
        return Ok(VideoEncodeProfile::Nothing);
    }
    if let Some(profile) = conservative(uncalibrated_encode_frames(
        provider_id,
        request.mode,
        frames,
    )) {
        return Ok(VideoEncodeProfile::UncalibratedConservative(profile));
    }
    if request.native_conditioning_bound {
        return Ok(VideoEncodeProfile::NativeWorkspaceBound);
    }
    Err({
        format!(
            "{provider_id}: {} with {} reference(s) encodes conditioning, but the provider \
                 publishes neither a calibrated encode cost nor a conservative VAE profile; \
                 refusing to admit the encode unpriced",
            request.mode, request.reference_count
        )
    })
}

/// The pinned runtime bundle's conditioning-encode cost (sc-20686, epic E8). Image or video
/// conditioning is VAE-encoded before denoise; the encode and decode phases never overlap, so the
/// floor takes the larger of the two compositions rather than their sum. The MLX bundle calibrates
/// the Wan-VAE families; an encode it does not calibrate, and every CUDA encode, is classified by
/// [`classify_video_encode_profile`] (sc-20688).
fn packaged_video_encode_profile(
    lane: VideoLane,
    provider_id: &str,
    request: VideoEncodeRequest<'_>,
    geometry: VideoAdmissionGeometry,
    // The conditioning encode runs whole on every rung: no memory strategy tiles it, so the
    // candidate's selection never changes its price (sc-20688).
    _selection: MemorySelection,
) -> Result<VideoEncodeProfile, String> {
    let frames = geometry.estimate_frames().max(1);
    #[cfg(target_os = "macos")]
    if lane == VideoLane::Mlx {
        let encode = |mode: &str, reference_count: u32| {
            crate::inference_runtime::mlx::conservative_video_encode_memory_profile(
                provider_id,
                mode,
                geometry.width,
                geometry.height,
                frames,
                reference_count,
            )
        };
        // The bundle answers `None` both for "encodes nothing" and for "not calibrated". A provider
        // that prices an image-conditioned probe calibrates its encoder, so its `None` here is its
        // own "encodes nothing".
        let answer = match encode(request.mode, request.reference_count) {
            Some(profile) => ProviderEncodeAnswer::Profile(profile),
            None if encode("image_to_video", 1).is_some() => ProviderEncodeAnswer::EncodesNothing,
            None => ProviderEncodeAnswer::Uncalibrated,
        };
        return classify_video_encode_profile(
            provider_id,
            request,
            frames,
            answer,
            |encode_frames| {
                crate::inference_runtime::mlx::conservative_video_decode_memory_profile(
                    provider_id,
                    geometry.width,
                    geometry.height,
                    encode_frames,
                )
            },
        );
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    if lane == VideoLane::Candle {
        return classify_video_encode_profile(
            provider_id,
            request,
            frames,
            ProviderEncodeAnswer::Uncalibrated,
            |encode_frames| {
                crate::inference_runtime::cuda::conservative_video_decode_memory_profile(
                    provider_id,
                    geometry.width,
                    geometry.height,
                    encode_frames,
                )
            },
        );
    }
    // A lane this build links no runtime bundle for prices no provider profile at all (the decode
    // resolver returns `None` here too); its historical weights-plus-headroom floor stands.
    let _ = (lane, provider_id, request, frames);
    Ok(VideoEncodeProfile::Nothing)
}

/// Evidence revision a candidate carries when the conditioning encode is its binding phase.
#[cfg(any(test, target_os = "macos"))]
const ENCODE_PROFILE_EVIDENCE_REVISION: &str = "video-provider-conservative-encode-profile-v1";
/// Evidence revision a candidate carries when an uncalibrated conditioning encode, priced at the
/// provider's conservative single-pass VAE profile, is its binding phase (sc-20688).
const UNCALIBRATED_ENCODE_PROFILE_EVIDENCE_REVISION: &str =
    "video-provider-uncalibrated-encode-conservative-profile-v1";

#[derive(Clone, Copy, Debug)]
struct ResolvedVideoDecodeProfile {
    profile: VideoDecodeMemoryProfile,
    evidence_revision: &'static str,
}

fn no_video_decode_profile(
    _lane: VideoLane,
    _provider_id: &str,
    _geometry: VideoAdmissionGeometry,
    _selection: MemorySelection,
) -> Result<Option<ResolvedVideoDecodeProfile>, String> {
    Ok(None)
}

/// Evidence revision of a decode priced at the provider planner's budgeted decision. Only the
/// macOS MLX lane prices a budgeted decode.
#[cfg(target_os = "macos")]
const BUDGETED_DECODE_PROFILE_EVIDENCE_REVISION: &str = "video-provider-budgeted-decode-profile-v1";

/// Resolve the exact provider-owned decode working set for the candidate being graded.
///
/// The selected MLX Wan rung-2 carrier has a narrower profile derived from the same provider planner
/// that executes the request. Every other supported candidate is priced at the decision the
/// provider will actually make (sc-20686, epic E8): an MLX provider whose decode plans its tiling
/// from the free memory it measures at decode time (the Wan family's `auto_tiling_budgeted`) is
/// priced at that planner's decision for the worker's applied MLX limit -- an upper bound of that
/// free memory, so never a smaller tile than the run picks -- instead of the single pass it would
/// tile away from, or at the operator's larger `WAN_VAE_BUDGET_GIB` override, which the planner
/// honours first ([`wan_decode_pricing_free_bytes`]). Without an applied limit, or for a provider
/// without a budget-planned decode, the provider's conservative single-pass profile. A runtime
/// bundle that exposes no profile returns `None`, preserving the historical weights-plus-headroom
/// floor; provider validation errors fail closed instead of being rewritten as an unprofiled
/// estimate.
fn packaged_video_decode_profile(
    lane: VideoLane,
    provider_id: &str,
    geometry: VideoAdmissionGeometry,
    selection: MemorySelection,
) -> Result<Option<ResolvedVideoDecodeProfile>, String> {
    video_decode_profile_at_mlx_limit(
        lane,
        provider_id,
        geometry,
        selection,
        wan_decode_pricing_free_bytes(
            crate::generator_cache::applied_mlx_memory_limit_bytes(),
            std::env::var(WAN_VAE_BUDGET_ENV).ok().as_deref(),
        ),
    )
}

/// The operator override the MLX (and Candle) Wan VAE-decode planner honours BEFORE its free-memory
/// probe (inference `mlx-gen-wan` `pipeline.rs` `resolve_free_aware_budget`): a positive float in
/// GiB, used directly as the planner's safe budget.
const WAN_VAE_BUDGET_ENV: &str = "WAN_VAE_BUDGET_GIB";

/// The share of free memory the Wan planner targets without an override (inference
/// `WAN_VAE_BUDGET_SAFE_FRAC`): the budgeted profile turns the free bytes it is given into the safe
/// budget `free x 0.85`, so an override budget is priced at the free bytes that yield it.
const WAN_VAE_BUDGET_SAFE_FRAC: f64 = 0.85;

/// The free bytes at which a budget-planned Wan decode is priced (sc-20688): the applied MLX limit
/// (an upper bound of the run's `limit - active`), or -- when `WAN_VAE_BUDGET_GIB` overrides the
/// run's budget with a larger one -- the free bytes whose safe budget is that override. The
/// planner's tile is monotone in its budget, so pricing at the larger never under-prices the decode
/// the run makes. The override is parsed exactly as the planner parses it (a positive float; any
/// other value leaves the free-memory probe in charge). Without an applied limit the caller prices
/// the conservative single pass, which bounds every plan.
fn wan_decode_pricing_free_bytes(
    mlx_limit_bytes: Option<u64>,
    budget_override: Option<&str>,
) -> Option<u64> {
    let limit = mlx_limit_bytes?;
    let Some(gib) = budget_override
        .and_then(|raw| raw.trim().parse::<f64>().ok())
        .filter(|gib| *gib > 0.0)
    else {
        return Some(limit);
    };
    // `as` saturates: an infinite override prices the single pass the planner then picks.
    let override_free = (gib * (1u64 << 30) as f64 / WAN_VAE_BUDGET_SAFE_FRAC).ceil() as u64;
    Some(limit.max(override_free))
}

/// [`packaged_video_decode_profile`] with the worker's applied MLX limit injected.
fn video_decode_profile_at_mlx_limit(
    lane: VideoLane,
    provider_id: &str,
    geometry: VideoAdmissionGeometry,
    selection: MemorySelection,
    mlx_limit_bytes: Option<u64>,
) -> Result<Option<ResolvedVideoDecodeProfile>, String> {
    let frames = geometry.estimate_frames().max(1);
    #[cfg(target_os = "macos")]
    if lane == VideoLane::Mlx {
        if selection.strategy == MemoryStrategy::BoundedDecode {
            if let (Some(tile_edge), Some(overlap)) = (
                selection.parameters.decode_tile_edge,
                selection.parameters.decode_overlap,
            ) {
                let selected = crate::inference_runtime::mlx::selected_video_decode_memory_profile(
                    provider_id,
                    geometry.width,
                    geometry.height,
                    frames,
                    tile_edge,
                    overlap,
                )
                .map_err(|error| {
                    format!(
                        "{provider_id}: selected video decode profile rejected the admitted carrier: {error}"
                    )
                })?;
                if let Some(profile) = selected {
                    return Ok(Some(ResolvedVideoDecodeProfile {
                        profile,
                        evidence_revision: "video-provider-selected-decode-profile-v1",
                    }));
                }
            }
            // No provider-selected profile means the runtime bundle has not exported a
            // load-bearing working set for this exact carrier. Do not apply the conservative
            // single-pass profile to a bounded-decode candidate: that would erase the very saving
            // the rung selects. The unchanged generic floor remains the honest fallback.
            return Ok(None);
        }
        if let Some((profile, _decision)) = mlx_limit_bytes.and_then(|limit| {
            crate::inference_runtime::mlx::budgeted_video_decode_memory_profile(
                provider_id,
                geometry.width,
                geometry.height,
                frames,
                limit,
            )
        }) {
            return Ok(Some(ResolvedVideoDecodeProfile {
                profile,
                evidence_revision: BUDGETED_DECODE_PROFILE_EVIDENCE_REVISION,
            }));
        }
        return Ok(
            crate::inference_runtime::mlx::conservative_video_decode_memory_profile(
                provider_id,
                geometry.width,
                geometry.height,
                frames,
            )
            .map(|profile| ResolvedVideoDecodeProfile {
                profile,
                evidence_revision: "video-provider-conservative-decode-profile-v1",
            }),
        );
    }
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    if lane == VideoLane::Candle {
        if selection.strategy == MemoryStrategy::BoundedDecode {
            return Ok(None);
        }
        return Ok(
            crate::inference_runtime::cuda::conservative_video_decode_memory_profile(
                provider_id,
                geometry.width,
                geometry.height,
                frames,
            )
            .map(|profile| ResolvedVideoDecodeProfile {
                profile,
                evidence_revision: "video-provider-conservative-decode-profile-v1",
            }),
        );
    }
    #[cfg(not(native_lane))]
    let _ = (lane, provider_id, selection, frames);
    let _ = mlx_limit_bytes;
    Ok(None)
}

/// A video request's identity for the selector, minus the geometry (which arrives per-call).
pub(crate) struct VideoRequestIdentity<'a> {
    /// Catalog model id. Kept distinct from `route`: two catalog entries may share one engine but
    /// do not thereby share measured artifact/overlay memory (LTX base vs Eros is the live case).
    pub(crate) model_id: &'a str,
    /// Catalog family, kept separate from the provider descriptor's implementation family. A
    /// custom/imported LTX-family entry cannot inherit the built-in base model's measurements.
    pub(crate) model_family: &'a str,
    /// The resolved engine id — the same `resolved_route` spelling every other admission cell uses.
    pub(crate) route: &'a str,
    /// Calibration mode. A text-to-video curve must not silently price an image/keyframe-conditioned
    /// request whose encoder/residency surface was not measured.
    pub(crate) mode: &'a str,
    /// Exact reference count and overlay identity. The only promoted curve currently covers zero
    /// references and no overlay, but these still travel through evidence identity so a future
    /// calibrated surface cannot accidentally inherit the base T2V cell.
    pub(crate) reference_count: u32,
    /// Input carrier shape. Count alone cannot distinguish image conditioning from another future
    /// reference transport, so both are part of curve/evidence identity.
    pub(crate) reference_shape: &'a str,
    /// Overlay identity. Provider-only video modes use the same sealed axis as resident
    /// adapters/enhancers (`provider_video_mode:<resolved mode>`), so a catalog T2V request
    /// cannot borrow the base carrier's curve after its provider workload changes.
    pub(crate) overlay: Option<&'a str>,
    /// Output rate is an evidence axis even when a fitted peak is frame-count based.
    pub(crate) fps: u32,
    pub(crate) lane: VideoLane,
    pub(crate) tier: MemoryNumericTier,
    pub(crate) transformer_variant: Option<Ltx25TransformerVariant>,
    pub(crate) decoder: Option<Ltx25Decoder>,
    /// The contract's live calibration ABI. Carried separately from the optional calibration
    /// identity so an ABI mismatch fails the fitted curve even if a malformed/legacy identity was
    /// minted with a misleading fingerprint.
    pub(crate) calibration_abi: u32,
}

/// Core's [`VideoStrategySelector`] seam, answered by the shared ladder selector.
pub(crate) struct LadderVideoSelector<'a> {
    identity: VideoRequestIdentity<'a>,
    contract: &'a MemoryProviderContract,
    /// Borrowed resolved carrier; row bounds are re-derived at each admitted geometry, never
    /// inferred from a filename, reference count or another request's cached identity.
    native_quant_request: Option<NativeQuantRequest<'a>>,
    planned: Option<(&'a PlannedVideoReservation, OffloadPolicy)>,
    budget: Option<Budget>,
    /// The activation-headroom allowance the caller already charges this load. Supplied, never
    /// derived here — see the module doc.
    headroom_bytes: u64,
    continuity_bytes: u64,
    /// The shared backend-neutral fitted-curve container. `None` is a normal fail-open state: every
    /// rung retains its pre-existing weights-plus-headroom floor candidate.
    curves: Option<&'a VideoMemoryCurveBundle>,
    /// Measured memory anchors (sc-22507, epic 22505). When the fitted curves miss, a matching
    /// anchor derives a per-phase estimate for the requested geometry analytically — including a
    /// `(geometry, frames)` cell that was never measured. `None` fails open to the floor.
    anchors: Option<&'a sceneworks_core::memory_anchor::MemoryAnchorStore>,
    /// Backend bundle resolver for the provider's load-bearing decode working set. Tests default to
    /// `None` so focused curve/floor fixtures do not accidentally inherit a real provider profile.
    decode_profile: VideoDecodeProfileResolver,
    /// Backend bundle resolver for the conditioning VAE-encode working set (sc-20686, epic E8).
    encode_profile: VideoEncodeProfileResolver,
    /// Provider-resident bytes captured as the conservative committed delta around the exact cold
    /// load. Fitted/floor laws model the complete run peak, while the post-load budget is
    /// incremental, so every estimate candidate is reduced by this fixed attribution exactly once.
    attributable_resident_bytes: u64,
    /// A provider claiming more attributable resident bytes than a candidate's complete peak is
    /// an accounting contradiction, not a zero-byte request. Remember it so the admission funnel
    /// can fail closed after core returns through its non-error selector seam.
    accounting_error: Option<String>,
    profile_error: std::cell::RefCell<Option<String>>,
    /// Every `(geometry, selection)` the selector chose, so the caller can recover the selected
    /// PARAMETERS for the geometry core reports as binding. Core's seam returns a rung; the
    /// per-request knobs need the whole `MemorySelection`, and re-deriving it would be a second
    /// selection.
    selections: Vec<VideoSelectedCandidate>,
    /// Unwidened resident candidate for every geometry core graded, paired with the ACTIVATION
    /// term that candidate declared (sc-22508). The refusal guard consumes the exact binding
    /// geometry's values, including any provider profile, instead of recomputing a profile-blind
    /// weights floor — or a headroom constant — after selection. Carrying the declared term is what
    /// keeps the guard's admitted ceiling identical to the one the selector graded even when the
    /// peak came from a decode profile or a warm resident credit.
    resident_floors: Vec<(VideoAdmissionGeometry, u64, Option<u64>)>,
    refusal_phases: Vec<(VideoAdmissionGeometry, VideoBindingPhase)>,
}

#[derive(Clone, Debug)]
struct VideoSelectedCandidate {
    binding_geometry: VideoAdmissionGeometry,
    selection: MemorySelection,
    /// Raw fitted/floor peak before the shared estimate margin. This is the exact demand basis the
    /// provider lifecycle context must receive; `Selection::needed_gb` is already widened.
    predicted_peak_bytes: u64,
    evidence_revision: String,
}

impl<'a> LadderVideoSelector<'a> {
    #[cfg(test)]
    pub(crate) fn new(
        identity: VideoRequestIdentity<'a>,
        contract: &'a MemoryProviderContract,
        budget: Option<Budget>,
        headroom_bytes: u64,
        attributable_resident_bytes: u64,
    ) -> Self {
        Self::with_curve_bundle(
            identity,
            contract,
            budget,
            headroom_bytes,
            attributable_resident_bytes,
            sceneworks_core::video_memory_curves::packaged_video_memory_curves(),
        )
    }

    fn with_curve_bundle(
        identity: VideoRequestIdentity<'a>,
        contract: &'a MemoryProviderContract,
        budget: Option<Budget>,
        headroom_bytes: u64,
        attributable_resident_bytes: u64,
        curves: Option<&'a VideoMemoryCurveBundle>,
    ) -> Self {
        Self {
            identity,
            contract,
            native_quant_request: None,
            planned: None,
            budget,
            headroom_bytes,
            continuity_bytes: 0,
            curves,
            anchors: sceneworks_core::memory_anchor::packaged_memory_anchors(),
            decode_profile: no_video_decode_profile,
            encode_profile: no_video_encode_profile,
            attributable_resident_bytes,
            accounting_error: None,
            profile_error: std::cell::RefCell::new(None),
            selections: Vec::new(),
            resident_floors: Vec::new(),
            refusal_phases: Vec::new(),
        }
    }

    /// Replace the packaged anchor store (tests only): focused floor/curve fixtures must be able
    /// to prove the anchor path carried — or did not carry — a selection.
    #[cfg(test)]
    fn with_anchor_store(
        mut self,
        anchors: Option<&'a sceneworks_core::memory_anchor::MemoryAnchorStore>,
    ) -> Self {
        self.anchors = anchors;
        self
    }

    fn with_profiles(
        identity: VideoRequestIdentity<'a>,
        contract: &'a MemoryProviderContract,
        budget: Option<Budget>,
        headroom_bytes: u64,
        attributable_resident_bytes: u64,
        curves: Option<&'a VideoMemoryCurveBundle>,
        decode_profile: VideoDecodeProfileResolver,
    ) -> Self {
        let mut selector = Self::with_curve_bundle(
            identity,
            contract,
            budget,
            headroom_bytes,
            attributable_resident_bytes,
            curves,
        );
        selector.decode_profile = decode_profile;
        selector
    }

    /// The gen-core backend this lane grades under. Exhaustive on [`VideoLane`] so a new lane
    /// cannot compile without choosing one — the same posture
    /// `memory_strategy::stale_measured_margin` takes on [`MemoryBackend`].
    pub(crate) const fn backend(&self) -> MemoryBackend {
        match self.identity.lane {
            VideoLane::Mlx => MemoryBackend::Mlx,
            VideoLane::Candle => MemoryBackend::Candle,
        }
    }
}

/// Which phase carries a rung's peak at one geometry.
///
/// A property of the GEOMETRY, not of the model: it is measured to flip inside a single model's
/// envelope (text binds at 11,904 latent tokens, decode at 14,080 — sc-18812). It is therefore
/// derived on every call and never cached, and no code here may assume a model has "a" binding
/// phase. This is the MLX-side answer to the question `KreaTurboPhasePeaks::binding_phase()`
/// answers on the candle side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VideoBindingPhase {
    Conditioning,
    Denoise,
    Decode,
}

/// The per-phase peaks one rung's prediction is made of.
///
/// **Deliberately not reduced to a scalar until the last possible moment.** sc-18810 measured every
/// candidate temporal form missing the AGGREGATE peak by at least 10.26 GiB — about 94x the
/// replicate noise floor — while the same forms land at 0.019–0.44 GiB *per phase*. A prediction
/// that is accurate at all is therefore phase-resolved, and the admission number is the **max over
/// phases**, exactly the discipline `KreaTurboPhasePeaks::peak_gb` already applies on the candle
/// side.
///
/// The fitted laws are **affine cross curves**
/// (`fixedGb + perMpxGb*mpx + perMpxFrameGb*mpx*frames + maxResidualGb`) with large,
/// phase-specific intercepts and conservative per-phase residual floors. A through-origin scalar
/// ratio like `mlx_fit_gate`'s `scaled(bytes) = bytes * scale` cannot express them, which is why
/// this seam keeps the three values apart rather than handing one number across. On an inapplicable
/// curve all three values carry the same historical weights+headroom floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PhasePeaks {
    pub(crate) conditioning_bytes: u64,
    pub(crate) denoise_bytes: u64,
    pub(crate) decode_bytes: u64,
}

impl PhasePeaks {
    /// The admission peak — the max over phases, taken at the single point a scalar is
    /// unavoidable (gen-core's `MemoryEvidence::predicted_peak_bytes` is one number).
    pub(crate) const fn peak_bytes(self) -> u64 {
        let mut peak = self.conditioning_bytes;
        if self.denoise_bytes > peak {
            peak = self.denoise_bytes;
        }
        if self.decode_bytes > peak {
            peak = self.decode_bytes;
        }
        peak
    }

    /// Which phase binds AT THIS GEOMETRY. Ties resolve to the LATER phase, matching
    /// `mlx_fit_gate::binding_phase` so the two never disagree on the same triple.
    pub(crate) const fn binding_phase(self) -> VideoBindingPhase {
        let mut phase = VideoBindingPhase::Conditioning;
        let mut peak = self.conditioning_bytes;
        if self.denoise_bytes >= peak {
            phase = VideoBindingPhase::Denoise;
            peak = self.denoise_bytes;
        }
        if self.decode_bytes >= peak {
            phase = VideoBindingPhase::Decode;
        }
        phase
    }
}

/// Any typed task profile opts this source into selected-task accounting, including a valid
/// selected zero. Only sources with NO typed profiles use the legacy route-wide scalar.
fn native_quant_adapter_overlay_bytes(
    native: &gen_core::h3_memory::NativeAllocationFacts,
    rows: gen_core::h3_memory::NativeRows,
    legacy_overlay: u64,
    window: Option<u32>,
) -> gen_core::Result<u64> {
    if native.tasks.iter().any(|task| task.adapter.is_some()) {
        native.adapter_resident_bytes_windowed(rows, window)
    } else {
        Ok(legacy_overlay)
    }
}

/// Strengthen the raw stage prediction with the provider's task-conditional DiT allocation
/// envelope. Precompute and denoise are successive instants of the existing Denoise phase:
/// compare them, never sum them. No host RSS/device sum and no second policy allowance here.
fn native_quant_phase_floor(
    contract: &MemoryProviderContract,
    selection: &MemorySelection,
    request: Option<NativeQuantRequest<'_>>,
    geometry: VideoAdmissionGeometry,
    mut ordinary: PhasePeaks,
) -> gen_core::Result<PhasePeaks> {
    let Some(native) = contract
        .phase_facts
        .as_ref()
        .and_then(|phase| phase.native_quant.as_ref())
    else {
        return Ok(ordinary);
    };
    let request = request.ok_or_else(|| {
        gen_core::Error::Unsupported(
            "native H3 allocation estimate requires the resolved request carrier".into(),
        )
    })?;
    let shape = request.shape_at(geometry);
    let rows = request.rows_at(native, geometry)?;
    let facts = contract.asset_facts;
    // H3's native pipeline unconditionally releases the conditioner and reference VAEs before
    // loading the DiT, even on Resident (PreserveLoadDefaults). Do not invent TE/VAE co-residency
    // by reusing another provider's optional-staging schedule. Keep unclassified base bytes.
    let unclassified = facts
        .base_bytes
        .saturating_sub(facts.transformer_bytes)
        .saturating_sub(facts.conditioning_bytes)
        .saturating_sub(facts.decoder_bytes);
    let window = if contract
        .engages_selection(selection, MemoryStrategy::BoundedTransformerResidency)
        && selection.parameters.window_component().includes_dit()
    {
        selection.parameters.transformer_window_size
    } else {
        None
    };
    // Native-main late consumer delta: when the source declares per-task adapter profiles, the
    // steady overlay is the SELECTED task's installed adapter residency — the native phase
    // methods already price the TOTAL install high-water (install peak minus resident, plus the
    // scoped forward scratch), so it is never added on top here. The route-independent global
    // overlay remains only as the legacy None-profile fallback.
    let steady_overlay =
        native_quant_adapter_overlay_bytes(native, rows, facts.overlay_bytes, window)?;
    // The source-owned window plan correlates root/refiner, current window, shared native
    // storage and retained tables. A full-component native floor would erase a valid rung 4.
    let denoise = if matches!(
        native.backend,
        gen_core::h3_memory::NativeBackend::Candle { .. }
    ) {
        let patch = native.selected_patch(shape)?;
        let scores = selection
            .parameters
            .attention_chunk_size
            .map(u64::from)
            .unwrap_or(gen_core_h3::veda::workspace::CUDA_DENSE_SCORE_ELEMENTS)
            .min(gen_core_h3::veda::workspace::CUDA_DENSE_SCORE_ELEMENTS);
        let mut limits = gen_core_h3::veda::workspace::Limits::for_backend(
            gen_core_h3::veda::workspace::Backend::Cuda,
        );
        limits.attention = scores.checked_mul(16).ok_or_else(|| {
            gen_core::Error::Unsupported("H3 CUDA attention workspace overflow".into())
        })?;
        match gen_core_h3::veda::workspace::for_video_request_with_patch_and_limits(
            shape,
            gen_core_h3::veda::workspace::Backend::Cuda,
            patch,
            limits,
        )? {
            Some(veda) => native.denoise_peak_bytes_with_veda(rows, window, &veda)?,
            None => native.denoise_peak_bytes_windowed(rows, window)?,
        }
    } else {
        native.denoise_peak_bytes_windowed(rows, window)?
    };
    let add = |base: u64, extra: u64| {
        base.checked_add(extra)
            .ok_or_else(|| gen_core::Error::Unsupported("H3 phase allocation size overflow".into()))
    };
    let native_denoise = add(
        add(
            native
                .precompute_peak_bytes_windowed(rows, window)?
                .max(denoise),
            unclassified,
        )?,
        steady_overlay,
    )?;
    ordinary.denoise_bytes = ordinary.denoise_bytes.max(native_denoise);
    if let Some(conditioning) = &native.conditioning {
        // Native-main late consumer delta: packed row counts follow the SELECTED partition's own
        // patch geometry, never the stock [1, 2, 2]. A source whose selected partition disagrees
        // with this request's geometry is surfaced here rather than priced at wrong rows.
        let workspace = gen_core_h3::h3_conditioning_memory::workspace_with_patch(
            &shape,
            conditioning,
            native.selected_patch(shape)?,
        )?;
        if workspace.conditioning_bytes > 0 {
            // TE/vision have been released before reference VAE/audio encoding. Their existing
            // prediction remains a separate maximum, never an invented co-resident weight sum.
            ordinary.conditioning_bytes = ordinary.conditioning_bytes.max(add(
                add(
                    native.conditioning_resident_bytes,
                    workspace.conditioning_bytes,
                )?
                .max(native.conditioning_load_bytes),
                unclassified,
            )?);
        }
        // Video and audio decode are serial, with independently resident decoder subsets.
        ordinary.decode_bytes = ordinary.decode_bytes.max(add(
            add(
                native.video_decode_resident_bytes,
                workspace.video_decode_bytes,
            )?
            .max(native.video_decode_load_bytes)
            .max(
                add(
                    native.audio_decode_resident_bytes,
                    workspace.audio_decode_bytes,
                )?
                .max(native.audio_decode_load_bytes),
            ),
            unclassified,
        )?);
    }
    Ok(ordinary)
}

/// The weights+headroom floor for one engaged composition, expressed per phase.
///
/// The fallback scalar is exactly
/// `mlx_fit_gate::estimate_floor_weights_bytes(contract, engaged) + headroom_bytes`, the same
/// number the cold-load residency gate already charges this load. It is phase-blind, so all three
/// phases carry it and [`PhasePeaks::peak_bytes`] returns that scalar unchanged.
#[cfg(test)]
fn floor_phase_peaks(
    contract: &MemoryProviderContract,
    engaged: &[MemoryStrategy],
    headroom_bytes: u64,
) -> PhasePeaks {
    let floor = crate::mlx_fit_gate::estimate_floor_weights_bytes(contract, engaged)
        .saturating_add(headroom_bytes);
    PhasePeaks {
        conditioning_bytes: floor,
        denoise_bytes: floor,
        decode_bytes: floor,
    }
}

/// Native H3 owns the actual stage residency for every backend and selection, including
/// correlated root/window/cache and selected TE inventories. Correct ordinary weights BEFORE
/// adding the existing activation allowance: a legacy cross-stage sum cannot be removed by
/// maxing a correct native floor afterward, and would falsely refuse independently fitting stages.
fn video_floor_weights_bytes(
    selector: &LadderVideoSelector<'_>,
    geometry: VideoAdmissionGeometry,
    selection: MemorySelection,
    engaged: &[MemoryStrategy],
) -> gen_core::Result<u64> {
    let contract = selector.contract;
    if let Some(native) = contract
        .phase_facts
        .as_ref()
        .and_then(|phase| phase.native_quant.as_ref())
    {
        let request = selector.native_quant_request.ok_or_else(|| {
            gen_core::Error::Unsupported(
                "native H3 allocation estimate requires the resolved request carrier".into(),
            )
        })?;
        let rows = request.rows_at(native, geometry)?;
        let component = selection.parameters.window_component();
        let bounded =
            contract.engages_selection(&selection, MemoryStrategy::BoundedTransformerResidency);
        let dit_window = if bounded && component.includes_dit() {
            selection.parameters.transformer_window_size
        } else {
            None
        };
        let dit = native.resident_peak_bytes_windowed(rows, dit_window)?;
        let facts = contract.asset_facts;
        let conditioning = native
            .conditioning_stream
            .as_ref()
            .filter(|_| bounded && component.includes_text_encoder())
            .map_or(facts.conditioning_bytes, |stream| {
                stream.peak_bytes(selection.parameters.transformer_window_size)
            });
        let encode = if request.shape.conditioning.is_empty() {
            0
        } else {
            native.conditioning_resident_bytes
        };
        let unclassified = facts
            .base_bytes
            .saturating_sub(facts.conditioning_bytes)
            .saturating_sub(facts.transformer_bytes)
            .saturating_sub(facts.decoder_bytes);
        // Same selected-task adapter rule as the phase floor: a declared profile's steady
        // residency replaces the route-independent global overlay; install high-water is priced
        // inside the native windowed peak, never added on top of it.
        let steady_overlay =
            native_quant_adapter_overlay_bytes(native, rows, facts.overlay_bytes, dit_window)?;
        return Ok(conditioning
            .max(encode)
            .max(native.video_decode_resident_bytes)
            .max(native.audio_decode_resident_bytes)
            .max(dit.saturating_add(steady_overlay))
            .saturating_add(unclassified));
    }
    Ok(if selector.backend() == MemoryBackend::Mlx {
        crate::mlx_fit_gate::mlx_fallback_weights_bytes(contract, engaged, selection.parameters)
    } else {
        crate::mlx_fit_gate::estimate_floor_weights_bytes(contract, engaged)
    })
}

/// H3 CUDA always stages these phases. Retain their separate source-derived weight lifetimes
/// before adding workspace: a decode-weight maximum must never be charged again during Veda.
fn native_cuda_phase_weights(
    selector: &LadderVideoSelector<'_>,
    geometry: VideoAdmissionGeometry,
    selection: MemorySelection,
) -> Option<gen_core::Result<PhasePeaks>> {
    if selector.identity.lane != VideoLane::Candle {
        return None;
    }
    let native = selector
        .contract
        .phase_facts
        .as_ref()?
        .native_quant
        .as_ref()?;
    Some((|| {
        let request = selector.native_quant_request.ok_or_else(|| {
            gen_core::Error::Unsupported("H3 CUDA allocation requires the resolved request".into())
        })?;
        let rows = request.rows_at(native, geometry)?;
        let facts = selector.contract.asset_facts;
        let bounded = selector
            .contract
            .engages_selection(&selection, MemoryStrategy::BoundedTransformerResidency);
        let component = selection.parameters.window_component();
        let window = if bounded && component.includes_dit() {
            selection.parameters.transformer_window_size
        } else {
            None
        };
        let conditioning = if bounded && component.includes_text_encoder() {
            native
                .conditioning_stream
                .as_ref()
                .ok_or_else(|| {
                    gen_core::Error::Unsupported(
                        "H3 CUDA source omits its text-encoder window facts".into(),
                    )
                })?
                .peak_bytes(selection.parameters.transformer_window_size)
        } else {
            facts.conditioning_bytes
        };
        let reference_encoders = if request.shape.conditioning.is_empty() {
            0
        } else {
            native.conditioning_resident_bytes
        };
        let overlay =
            native_quant_adapter_overlay_bytes(native, rows, facts.overlay_bytes, window)?;
        let unclassified = facts
            .base_bytes
            .saturating_sub(facts.transformer_bytes)
            .saturating_sub(facts.conditioning_bytes)
            .saturating_sub(facts.decoder_bytes);
        let add = |base: u64, extra: u64| {
            base.checked_add(extra).ok_or_else(|| {
                gen_core::Error::Unsupported("H3 CUDA phase allocation size overflow".into())
            })
        };
        let phase = |base: u64| add(add(base, unclassified)?, selector.headroom_bytes);
        Ok(PhasePeaks {
            conditioning_bytes: phase(conditioning.max(reference_encoders))?,
            denoise_bytes: phase(add(
                native.resident_peak_bytes_windowed(rows, window)?,
                overlay,
            )?)?,
            decode_bytes: {
                let weights = native
                    .video_decode_resident_bytes
                    .max(native.audio_decode_resident_bytes);
                if native.conditioning.is_some() {
                    // The source-owned VAE graph below prices its complete serial decode workspace
                    // and constructor. A generic transformer activation allowance describes a
                    // different lifetime and must not shadow that complete decoder graph.
                    add(weights, unclassified)?
                } else {
                    phase(weights)?
                }
            },
        })
    })())
}

/// The historical activation floor, strengthened by the provider's own decode working set when the
/// selected runtime bundle exposes one. The generic allowance remains a lower bound: a decode-only
/// profile cannot prove that conditioning or denoise need less activation memory. Conversely, a
/// profile above that allowance is load-bearing and may create a real geometry-dependent refusal.
fn profiled_floor_phase_peaks(
    selector: &LadderVideoSelector<'_>,
    geometry: VideoAdmissionGeometry,
    selection: MemorySelection,
    engaged: &[MemoryStrategy],
) -> (PhasePeaks, Option<&'static str>) {
    let weights = match video_floor_weights_bytes(selector, geometry, selection, engaged) {
        Ok(weights) => weights,
        Err(error) => {
            *selector.profile_error.borrow_mut() = Some(error.to_string());
            // Never graded: the selector propagates the provider accounting error as a refusal.
            return (
                PhasePeaks {
                    conditioning_bytes: 0,
                    denoise_bytes: 0,
                    decode_bytes: 0,
                },
                None,
            );
        }
    };
    let scalar = weights.saturating_add(selector.headroom_bytes);
    let generic = PhasePeaks {
        conditioning_bytes: scalar,
        denoise_bytes: scalar,
        decode_bytes: scalar,
    };
    let resolved = match (selector.decode_profile)(
        selector.identity.lane,
        &selector.contract.provider_id,
        geometry,
        selection,
    ) {
        Ok(resolved) => resolved,
        Err(error) => {
            *selector.profile_error.borrow_mut() = Some(error);
            return (generic, None);
        }
    };
    let decoder_bytes = selector.contract.asset_facts.decoder_bytes;
    let mut floor = generic.peak_bytes();
    let mut revision = None;
    if let Some(resolved) = resolved {
        let Some(profiled) = resolved
            .profile
            .checked_composed_peak(weights, decoder_bytes)
        else {
            *selector.profile_error.borrow_mut() = Some(format!(
                "{} decode profile cannot compose contract weights {} with decoder bytes {}; refusing inconsistent provider accounting",
                selector.contract.provider_id, weights, decoder_bytes,
            ));
            return (generic, None);
        };
        floor = floor.max(profiled);
        revision = Some(resolved.evidence_revision);
    }
    // sc-20686 (epic E8): the conditioning encode is its own phase. It never overlaps the decode, so
    // it raises the floor only where it is the larger composition. sc-20688: an encode the provider
    // has not calibrated is priced at its conservative profile, or refused, never skipped -- on
    // every rung, bounded decode included.
    let encode = match (selector.encode_profile)(
        selector.identity.lane,
        &selector.contract.provider_id,
        VideoEncodeRequest {
            mode: selector.identity.mode,
            reference_count: selector.identity.reference_count,
            native_conditioning_bound: selector.native_quant_request.is_some()
                && selector
                    .contract
                    .phase_facts
                    .as_ref()
                    .and_then(|phase| phase.native_quant.as_ref())
                    .and_then(|native| native.conditioning.as_ref())
                    .is_some(),
        },
        geometry,
        selection,
    ) {
        Ok(VideoEncodeProfile::Nothing) => None,
        Ok(VideoEncodeProfile::NativeWorkspaceBound) => {
            // The real carrier's positive encode workspace is merged with raw stage peaks
            // below. This classification is not "encodes nothing" and grants no free encode.
            None
        }
        #[cfg(any(test, target_os = "macos"))]
        Ok(VideoEncodeProfile::Calibrated(profile)) => {
            Some((profile, ENCODE_PROFILE_EVIDENCE_REVISION))
        }
        Ok(VideoEncodeProfile::UncalibratedConservative(profile)) => {
            Some((profile, UNCALIBRATED_ENCODE_PROFILE_EVIDENCE_REVISION))
        }
        Err(error) => {
            *selector.profile_error.borrow_mut() = Some(error);
            return (generic, None);
        }
    };
    if let Some((encode, encode_revision)) = encode {
        let Some(encoded) = encode.checked_composed_peak(weights, decoder_bytes) else {
            *selector.profile_error.borrow_mut() = Some(format!(
                "{} encode profile cannot compose contract weights {} with decoder bytes {}; refusing inconsistent provider accounting",
                selector.contract.provider_id, weights, decoder_bytes,
            ));
            return (generic, None);
        };
        if encoded > floor {
            floor = encoded;
            revision = Some(encode_revision);
        }
    }
    (
        PhasePeaks {
            conditioning_bytes: floor,
            denoise_bytes: floor,
            decode_bytes: floor,
        },
        revision,
    )
}

fn curve_backend(lane: VideoLane) -> VideoCurveBackend {
    match lane {
        VideoLane::Mlx => VideoCurveBackend::Mlx,
        VideoLane::Candle => VideoCurveBackend::Candle,
    }
}

fn curve_load_shape(load_shape: gen_core::LoadShape) -> VideoCurveLoadShape {
    match load_shape {
        gen_core::LoadShape::EagerMaterialization => VideoCurveLoadShape::EagerMaterialization,
        gen_core::LoadShape::DeferredMaterialization => {
            VideoCurveLoadShape::DeferredMaterialization
        }
    }
}

fn curve_decode_pass(decode_pass: VideoDecodePass) -> VideoCurveDecodePass {
    match decode_pass {
        VideoDecodePass::SinglePass => VideoCurveDecodePass::SinglePass,
        VideoDecodePass::Tiled => VideoCurveDecodePass::Tiled,
        VideoDecodePass::Unmodelled => VideoCurveDecodePass::Unmodelled,
    }
}

// There is deliberately no anchor-currency predicate in this module any more (sc-22738). Until this
// story `anchor_currency_matches` compared an anchor's loader-closure digest (sc-22511) with the
// packaged declaration and every anchor lookup on every lane — this module's video derivation,
// `mlx_fit_gate::mlx_image_anchor_match`, `vram_gate::krea_store_anchor` and
// `candle_memory_strategy::candle_image_anchor` — refused a stale anchor, which floored the cell.
// Michael's standing rule: the runtime ALWAYS behaves as if the measurement were valid. The digest
// is a re-capture signal for `scripts/measure-memory-catalog.mjs`, `generate-memory-matrix.mjs`
// and `stale-lane-report.mjs`; the runtime carries no function that could express "stale".

/// The component bytes the image derivation law subtracts from an anchor's measured peaks and
/// re-adds per the request's regime (sc-22663, epic 22657 E3), read off the live provider
/// contract's asset facts. The law takes them as an explicit argument because the anchor store
/// carries none today; this is the single translation from `gen_core` to the core type, shared by
/// both image lanes' anchor consumers.
pub(crate) fn anchor_component_bytes(
    facts: gen_core::MemoryAssetFacts,
) -> sceneworks_core::memory_anchor::ComponentBytes {
    sceneworks_core::memory_anchor::ComponentBytes {
        conditioning: facts.conditioning_bytes,
        transformer: facts.transformer_bytes,
        decoder: facts.decoder_bytes,
    }
}

/// The architecture facts the image derivation law scales its residues by (sc-22663, epic 22657
/// E3), read off the live provider contract's `architecture_facts` block (sc-22667) — the
/// companion translation to [`anchor_component_bytes`], shared by both image lanes' anchor
/// consumers (`candle_memory_strategy::CandleLadderAnchors::packaged` and the MLX estimate
/// floor) and the ONE worker-edge seam through which gen-core's facts reach the core law.
///
/// WHY THE INPUT DIFFERS FROM ITS COMPANION'S, and why that is not an oversight to "fix" by
/// matching signatures: [`anchor_component_bytes`] takes [`gen_core::MemoryAssetFacts`] because
/// component bytes are a property of the resolved ASSET — the weight files this tier actually
/// loads — and the contract already decomposes them there. Architecture facts are a property of
/// the MODEL's topology (head count, head dim, block count, patch size, VAE scales, activation
/// dtype width) and are identical across every tier and asset set of one model, so they live on
/// the CONTRACT-level [`gen_core::MemoryArchitectureFacts`] block rather than in per-tier asset
/// facts.
///
/// AXIS BY AXIS, `None` PRESERVED. The two structs state the same eight axes in the same units;
/// the contract's block is destructured exhaustively, so a ninth axis added upstream is a compile
/// error here rather than a silently dropped fact. An absent axis stays absent: the law documents
/// `None` as "leave the residue this fact would have scaled UNSCALED" (core test
/// `missing_facts_leave_residues_unscaled_and_never_shrink_the_estimate`), so a contract that
/// states nothing — the registry's weights-free sentinel surfaces, a single-file import, a
/// provider that has not adopted the block — prices its bounded rungs at their unbounded residue,
/// never below it. Nothing is defaulted to zero: a zero axis is not a fact (a defaulted `0` would
/// poison every ratio that multiplies by it), and gen-core's own facts conformance
/// (`MemoryArchitectureFacts::zero_valued_axes`) refuses one at the provider.
pub(crate) fn architecture_facts_from_contract(
    contract: &MemoryProviderContract,
) -> sceneworks_core::memory_anchor::ArchitectureFacts {
    #[cfg(test)]
    if let Some(facts) = INJECTED_ARCHITECTURE_FACTS.with(std::cell::Cell::get) {
        return facts;
    }
    let &gen_core::MemoryArchitectureFacts {
        attention_heads,
        head_dim,
        transformer_blocks,
        patch_size,
        latent_channels,
        vae_spatial_scale,
        vae_temporal_scale,
        activation_dtype_width,
        // A statement about attention growth, not a byte or geometry axis: the anchor law's
        // scaling facts do not carry it (the resident growth reads it off the contract).
        attention_score_budget_elements: _,
    } = &contract.architecture_facts;
    sceneworks_core::memory_anchor::ArchitectureFacts {
        attention_heads,
        head_dim,
        transformer_blocks,
        patch_size,
        latent_channels,
        vae_spatial_scale,
        vae_temporal_scale,
        activation_dtype_width,
    }
}

#[cfg(test)]
thread_local! {
    static INJECTED_ARCHITECTURE_FACTS: std::cell::Cell<
        Option<sceneworks_core::memory_anchor::ArchitectureFacts>,
    > = const { std::cell::Cell::new(None) };
}

/// Test seam (sc-22667): stand `facts` in for what [`architecture_facts_from_contract`] reads off
/// the contract, for the lifetime of the returned guard, so a fixture can grade the lanes' rung
/// ratios through their PRODUCTION admission paths on a fixture contract that states no facts of
/// its own. The same shape as `vram_gate::tests::with_injected_anchor_store`.
#[cfg(test)]
#[must_use = "the injection lasts exactly as long as the guard"]
pub(crate) struct InjectedArchitectureFacts;

#[cfg(test)]
impl Drop for InjectedArchitectureFacts {
    fn drop(&mut self) {
        INJECTED_ARCHITECTURE_FACTS.with(|cell| cell.set(None));
    }
}

#[cfg(test)]
pub(crate) fn inject_architecture_facts(
    facts: sceneworks_core::memory_anchor::ArchitectureFacts,
) -> InjectedArchitectureFacts {
    INJECTED_ARCHITECTURE_FACTS.with(|cell| cell.set(Some(facts)));
    InjectedArchitectureFacts
}

/// Derive per-phase peaks from the measured memory anchor for this
/// `(model, tier, lane, transformer variant, decoder)` coordinate (sc-22507, epic 22505), for the
/// exact regime of the candidate being graded.
///
/// Deliberately NOT hull-restricted: the whole point of the anchor + analytic derivation is that
/// a request at a `(geometry, frames)` never measured is priced from the anchor plus architecture
/// facts instead of falling to the phase-blind floor. Identity stays strict — model, family, route,
/// provider, lane, tier, pipeline variant/decoder, mode, overlay-free, reference-free — and the
/// anchor store itself is validated against the retained evidence it was extracted from at load.
/// Loader-closure currency is NOT a conjunct (sc-22738).
fn anchor_derived_phase_peaks<'a>(
    selector: &LadderVideoSelector<'a>,
    geometry: VideoAdmissionGeometry,
    engaged: &[MemoryStrategy],
) -> Option<(PhasePeaks, &'a str)> {
    use sceneworks_core::memory_anchor::{AnchorBackend, AnchorDeriveRequest};

    let store = selector.anchors?;
    let identity = &selector.identity;
    let backend = match identity.lane {
        VideoLane::Mlx => AnchorBackend::Mlx,
        VideoLane::Candle => AnchorBackend::Candle,
    };
    // The pipeline cell stays part of the lookup key, exactly as it is for the fitted curve — but
    // since the epic 22505 feature-end fix round (E2) an unmeasured (variant, decoder) cell no
    // longer falls straight to the floor: `derive_video_phase_peaks_for_cell` prices it from a
    // SIBLING anchor of the same (model, tier, lane) plus the bound component deltas (the
    // variant's adapter/refiner file sizes, the decoder's weight file sizes, from the shipped
    // inventory), and refuses — floor again — whenever an axis has no bound delta.
    //
    // The pipeline axes travel as the request states them (sc-22736): an LTX-2.5 request carries
    // both and resolves its exact or sibling cell as before; a Wan 2.2 / SCAIL-2 / LTX-2.3 request
    // carries neither and resolves the axis-free anchor of its `(model, tier, lane)`, which the core
    // law prices at and below its measured point only.
    //
    // `decode_tiled` is keyed on the ENGAGED RUNG, not on `geometry.decode_pass`, because the rung
    // is what actually bounds the decoder's working set: the rung is the selected memory strategy
    // the provider will execute, while `decode_pass` describes how the caller intends to walk the
    // clip. A `VideoDecodePass::Tiled` request without the rung is therefore priced by the
    // single-pass voxel law — an over-estimate, and the safe direction. The fitted path keys on
    // both because its curves are measured per `(rung, decode_pass)` cell; the anchor derivation
    // has one law per regime and only the rung selects between them.
    let derivation = store.derive_video_phase_peaks_for_cell(
        identity.model_id,
        backend,
        crate::mlx_fit_gate::plan_tier_key(identity.tier),
        identity.transformer_variant,
        identity.decoder,
        AnchorDeriveRequest {
            width: geometry.width,
            height: geometry.height,
            frames: geometry.estimate_frames(),
            decode_tiled: engaged.contains(&MemoryStrategy::BoundedDecode),
            transformer_windowed: engaged.contains(&MemoryStrategy::BoundedTransformerResidency),
            deferred_materialization: selector.contract.load_shape
                == gen_core::LoadShape::DeferredMaterialization,
        },
    )?;
    // The identity conjuncts are graded on the anchor the derivation actually priced from — the
    // exact anchor, or the sibling the delta path crossed to — so a sibling can no more launder a
    // foreign provider/route/currency than the exact anchor could.
    //
    // The conditioning surface is an identity conjunct graded against the ANCHOR'S OWN record
    // (sc-22736), not a blanket refusal of every conditioned request: a Wan 2.2 I2V or SCAIL-2
    // anchor is measured WITH its one reference and prices exactly that surface, while the
    // overlay-free, zero-reference LTX anchors still refuse every other surface as before.
    let anchor = derivation.anchor;
    if anchor.model_family != identity.model_family
        || anchor.mode != identity.mode
        || anchor.route != identity.route
        || anchor.provider != selector.contract.provider_id
        || anchor.overlay.as_deref() != identity.overlay
        || anchor.reference_count != identity.reference_count
    {
        return None;
    }
    let derived = derivation.phases;
    Some((
        PhasePeaks {
            conditioning_bytes: derived.conditioning,
            denoise_bytes: derived.denoise,
            decode_bytes: derived.decode,
        },
        anchor.id.as_str(),
    ))
}

/// Prefer the exact fitted per-phase curve for this cell; otherwise preserve the established
/// weights-plus-headroom floor byte-for-byte. The lookup itself owns every fail-closed identity and
/// geometry check, including lane/closure/load-shape/mode and the measured area-by-voxel hull.
///
/// There is deliberately no binding-phase flip band here. Each phase has its own fitted law and the
/// scalar is the max over those three evaluations at this exact geometry, so a phase crossing is a
/// result of the measured curves rather than an extrapolation away from one scalar anchor.
#[cfg(test)]
fn fitted_or_floor_phase_peaks<'a>(
    selector: &LadderVideoSelector<'a>,
    geometry: VideoAdmissionGeometry,
    strategy: MemoryStrategy,
    engaged: &[MemoryStrategy],
) -> (
    PhasePeaks,
    CandidateBasis,
    Option<&'a str>,
    Option<&'static str>,
) {
    fitted_or_floor_phase_peaks_for_selection(
        selector,
        geometry,
        MemorySelection {
            strategy,
            parameters: crate::mlx_fit_gate::estimate_floor_smallest_parameters(
                selector.contract,
                engaged,
            )
            .unwrap_or_default(),
            tier: selector.identity.tier,
        },
        engaged,
    )
}

fn fitted_or_floor_phase_peaks_for_selection<'a>(
    selector: &LadderVideoSelector<'a>,
    geometry: VideoAdmissionGeometry,
    selection: MemorySelection,
    engaged: &[MemoryStrategy],
) -> (
    PhasePeaks,
    CandidateBasis,
    Option<&'a str>,
    Option<&'static str>,
) {
    if let Some(native) = native_cuda_phase_weights(selector, geometry, selection) {
        let phases = match native {
            Ok(phases) => phases,
            Err(error) => {
                *selector.profile_error.borrow_mut() = Some(error.to_string());
                PhasePeaks {
                    conditioning_bytes: 0,
                    denoise_bytes: 0,
                    decode_bytes: 0,
                }
            }
        };
        // The retained measurements still describe their original resident geometry. This
        // candidate uses the provider's complete source/request estimator at the chosen policy.
        return (
            phases,
            CandidateBasis::EstimateFloor,
            None,
            Some("h3-cuda-native-phase-estimate-v1"),
        );
    }
    let strategy = selection.strategy;
    let fitted = selector
        .curves
        .zip(selector.contract.calibration.as_ref())
        .and_then(|(bundle, calibration)| {
            if calibration.abi != selector.identity.calibration_abi {
                return None;
            }
            let transformer_variant = selector.identity.transformer_variant?;
            let decoder = selector.identity.decoder?;
            let curve_overlay = video_curve_overlay(selector.identity.overlay);
            bundle.evaluate(VideoCurveQuery {
                model_id: selector.identity.model_id,
                model_family: selector.identity.model_family,
                route: selector.identity.route,
                provider: &selector.contract.provider_id,
                backend: curve_backend(selector.identity.lane),
                tier: crate::mlx_fit_gate::plan_tier_key(selector.identity.tier),
                transformer_variant,
                decoder,
                mode: selector.identity.mode,
                reference_shape: selector.identity.reference_shape,
                reference_count: selector.identity.reference_count,
                frames_per_second: selector.identity.fps,
                overlay: curve_overlay.as_deref(),
                rung: rung_of(strategy),
                load_shape: curve_load_shape(selector.contract.load_shape),
                calibration_abi: selector.identity.calibration_abi,
                calibration_fingerprint: &calibration.fingerprint,
                decode_pass: curve_decode_pass(geometry.decode_pass),
                geometry: VideoCurveGeometry {
                    width: geometry.width,
                    height: geometry.height,
                    frames: geometry.estimate_frames(),
                    batch: geometry.batch,
                },
            })
        });
    if let Some(evaluation) = fitted {
        // This candidate is the narrowly ratified binding-phase exemption documented and pinned in
        // `ladder_margin_policy`: every phase has its own residual-bounded law and the scalar below
        // is their request-geometry maximum.
        return (
            PhasePeaks {
                conditioning_bytes: evaluation.phases.conditioning,
                denoise_bytes: evaluation.phases.denoise,
                decode_bytes: evaluation.phases.decode,
            },
            CandidateBasis::EstimateFittedCurve,
            Some(evaluation.curve_id),
            None,
        );
    }
    // Anchor + analytic derivation (sc-22507): between the exact fitted curve and the
    // phase-blind floor. A never-measured (geometry, frames) cell is priced from the one
    // measured anchor for this (model, tier, lane); the shared selector then applies its
    // ordinary backend estimate margin, exactly as it does for fitted-curve candidates.
    if let Some((derived, anchor_id)) = anchor_derived_phase_peaks(selector, geometry, engaged) {
        return (
            derived,
            CandidateBasis::EstimateAnchorDerived {
                lane: AnchorDerivationLane::Video,
            },
            Some(anchor_id),
            None,
        );
    }
    let (floor, profile_revision) =
        profiled_floor_phase_peaks(selector, geometry, selection, engaged);
    (floor, CandidateBasis::EstimateFloor, None, profile_revision)
}

/// The gen-core geometry for one video admission cell.
///
/// Requested rows retain the actual clip length because `MemoryGeometry` is calibration/evidence
/// identity: f9/chunk8 and f25/chunk8 must not collide. A synthetic single-pass-cap row uses the
/// interior cap it evaluates, so the non-monotonic cap peak can still bind the request.
fn video_memory_geometry(geometry: VideoAdmissionGeometry, reference_count: u32) -> MemoryGeometry {
    MemoryGeometry {
        width: geometry.width,
        height: geometry.height,
        batch: geometry.batch.max(1),
        frames: geometry.estimate_frames().max(1),
        reference_count,
    }
}

/// Native floor synthesis prices the finite declared scope domain rather than silently falling
/// back to Dit. The existing selector retains its highest-footprint-fit performance preference
/// and its minimum-demand refusal; no bounds or margins are changed here.
fn video_estimate_selections(
    contract: &MemoryProviderContract,
    tier: MemoryNumericTier,
) -> Vec<MemorySelection> {
    let native = contract
        .phase_facts
        .as_ref()
        .and_then(|phase| phase.native_quant.as_ref())
        .is_some();
    let native_cuda = native && contract.backend.backend_kind() == gen_core::MemoryBackend::Candle;
    let mut selections = Vec::new();
    for strategy in MemoryStrategy::ALL {
        // A request can require more than the smallest score budget for even one attention
        // row. Grade the provider's finite domain rather than abandoning the entire rung.
        if native_cuda {
            if let Ok(domain) = contract.selection_space(strategy, tier, false) {
                selections.extend(domain);
            }
            continue;
        }
        let engaged = contract.engaged_composition(strategy);
        let Some(parameters) =
            crate::mlx_fit_gate::estimate_floor_smallest_parameters(contract, &engaged)
        else {
            continue;
        };
        let mut scopes = if native && strategy == MemoryStrategy::BoundedTransformerResidency {
            contract
                .capability(strategy)
                .map(|capability| capability.parameters.transformer_window_components.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if scopes.is_empty() {
            selections.push(MemorySelection {
                strategy,
                parameters,
                tier,
            });
        } else {
            // max_by keeps the last equal candidate: keep the legacy cheapest scope on exact
            // footprint ties, while unequal footprints are graded by existing selector policy.
            scopes.sort_by_key(|scope| std::cmp::Reverse(*scope));
            for scope in scopes {
                selections.push(MemorySelection {
                    strategy,
                    parameters: gen_core::MemoryStrategyParameters {
                        transformer_window_component: (scope
                            != gen_core::TransformerComponent::Dit)
                            .then_some(scope),
                        ..parameters
                    },
                    tier,
                });
            }
        }
    }
    selections
}

impl VideoStrategySelector for LadderVideoSelector<'_> {
    fn select(&mut self, geometry: VideoAdmissionGeometry) -> VideoRungSelection {
        let memory_geometry = video_memory_geometry(geometry, self.identity.reference_count);
        let backend = self.backend();
        let calibration_fingerprint = self
            .contract
            .calibration
            .as_ref()
            .map(|identity| identity.fingerprint.as_str());

        // Exact-fitted-or-floor candidates for the provider's OWN executable rungs/scopes. A rung
        // the provider has not wired is never offered — predicting a saving the provider will
        // silently ignore is how a staged prediction turns into a SIGKILL
        // (`mlx_fit_gate::engine_supports_sequential`'s rationale, applied through the contract).
        //
        // The SHARED selector enforces it, and nothing here restates the check. Two candidate-side
        // guards were written, found unkillable by individual mutation, and removed rather than
        // kept with tests shaped to match them:
        //
        // * `support == MemoryStrategySupport::Implemented` — gen-core's `validate_selection`
        //   rejects every non-`Implemented` support at `memory_strategy.rs:1458`.
        // * `contract.validate_selection(&selection)` — `memory_strategy::candidate_exclusion`
        //   runs exactly that call on every candidate (`memory_strategy.rs:466`) and excludes it
        //   as `Invalid`.
        //
        // `mlx_fit_gate::synthesize_estimate_ladder` carries both as a pre-filter; here they would
        // be a second copy of selection policy, which is what epic decision 3 says not to build.
        // `a_rung_whose_prerequisite_is_unmet_is_not_offered` pins that the shared exclusion is in
        // force on the video lane, rather than assuming it.
        let mut synthesized = Vec::new();
        let mut excluded_profile_error = None;
        let native_cuda = self.identity.lane == VideoLane::Candle
            && self
                .contract
                .phase_facts
                .as_ref()
                .and_then(|facts| facts.native_quant.as_ref())
                .is_some();
        for selection in video_estimate_selections(self.contract, self.identity.tier) {
            let strategy = selection.strategy;
            let engaged = self.contract.engaged_composition(strategy);
            // Phase-resolved for as long as possible: the scalar is taken only here, where
            // gen-core's evidence type forces one.
            let (phase_peaks, basis, curve_id, profile_revision) =
                fitted_or_floor_phase_peaks_for_selection(self, geometry, selection, &engaged);
            let phase_peaks = match native_quant_phase_floor(
                self.contract,
                &selection,
                self.native_quant_request,
                geometry,
                phase_peaks,
            ) {
                Ok(peaks) => peaks,
                Err(error) => {
                    if !native_cuda {
                        *self.profile_error.borrow_mut() = Some(error.to_string());
                        return VideoRungSelection::Undecidable;
                    }
                    excluded_profile_error = Some(error.to_string());
                    self.profile_error.borrow_mut().take();
                    continue;
                }
            };
            let profile_error = self.profile_error.borrow_mut().take();
            if let Some(error) = profile_error {
                if !native_cuda {
                    *self.profile_error.borrow_mut() = Some(error);
                    return VideoRungSelection::Undecidable;
                }
                excluded_profile_error = Some(error);
                continue;
            }
            let mut phase_peaks = phase_peaks;
            if let Some((planned, load_policy)) = self.planned {
                // The measured stage may already include these buffers. Compare it with the
                // independently known simultaneous allocations before crediting resident weights.
                let (denoise_weights, decode_weights) =
                    planned_stage_weights(self.contract, self.identity.lane, strategy, load_policy);
                let with_credit = |live, stage_weight| {
                    planned_phase_before_credit(
                        live,
                        stage_weight,
                        self.contract.total_resident_bytes(),
                        self.attributable_resident_bytes,
                    )
                };
                let denoise = with_credit(planned.denoise_live_bytes, denoise_weights);
                let decode = with_credit(planned.decode_live_bytes, decode_weights);
                let (Some(denoise), Some(decode)) = (denoise, decode) else {
                    self.accounting_error = Some("planned video phase byte bound overflow".into());
                    return VideoRungSelection::Undecidable;
                };
                phase_peaks.denoise_bytes = phase_peaks.denoise_bytes.max(denoise);
                phase_peaks.decode_bytes = phase_peaks.decode_bytes.max(decode);
            }
            let absolute_predicted_peak_bytes = phase_peaks.peak_bytes();
            let Some(base_peak_bytes) =
                absolute_predicted_peak_bytes.checked_sub(self.attributable_resident_bytes)
            else {
                self.accounting_error = Some(format!(
                    "{} live resident attribution {} exceeds modeled total peak {} for {:?}; \
                     refusing an inconsistent video budget",
                    self.identity.route,
                    self.attributable_resident_bytes,
                    absolute_predicted_peak_bytes,
                    strategy,
                ));
                return VideoRungSelection::Undecidable;
            };
            // Add the native carry bound to the binding ordinary phase. The floor's activation
            // margin below applies to the ordinary estimate.
            let Some(predicted_peak_bytes) = base_peak_bytes.checked_add(self.continuity_bytes)
            else {
                self.accounting_error = Some("H3 continuity video peak overflow".to_owned());
                return VideoRungSelection::Undecidable;
            };
            // sc-22508: the activation slice of the peak THIS ITERATION actually constructed, not
            // the headroom the selector was handed.
            //
            // Both floor shapes reaching here decompose, and neither decomposes as `headroom`:
            // `floor_phase_peaks` builds `estimate_floor_weights_bytes + headroom_bytes`, while
            // `profiled_floor_phase_peaks` may raise that to the provider's own
            // `checked_composed_peak`, whose activation slice is `profiled - weights` and can be
            // multiples of the generic headroom (a 55 GiB profiled peak over 20 GiB of weights
            // carries 35 GiB of activation, not 18). The peak is then reduced by
            // `attributable_resident_bytes`, which credits already-resident WEIGHTS — so the
            // counted-weights term shrinks and the activation term does not.
            //
            // Deriving it as `peak - counted_weights` gets both shapes right by construction and
            // can never exceed the peak it grades, which a declared constant can (warm path, small
            // floor). Fitted-curve and anchor-derived peaks are phase-resolved and carry no split.
            let unmodeled_activation_bytes = if matches!(basis, CandidateBasis::EstimateFloor) {
                let weights = match video_floor_weights_bytes(self, geometry, selection, &engaged) {
                    Ok(weights) => weights,
                    Err(error) => {
                        *self.profile_error.borrow_mut() = Some(error.to_string());
                        return VideoRungSelection::Undecidable;
                    }
                };
                let counted_weights = weights.saturating_sub(self.attributable_resident_bytes);
                Some(base_peak_bytes.saturating_sub(counted_weights))
            } else {
                None
            };
            if strategy == MemoryStrategy::Resident {
                self.resident_floors.push((
                    geometry,
                    predicted_peak_bytes,
                    unmodeled_activation_bytes,
                ));
            }
            let evidence = crate::mlx_fit_gate::estimate_evidence(
                self.contract,
                backend,
                self.identity.tier,
                self.identity.mode,
                self.identity.overlay,
                memory_geometry,
                selection,
                predicted_peak_bytes,
                calibration_fingerprint,
            );
            synthesized.push((
                selection,
                evidence,
                phase_peaks,
                basis,
                curve_id,
                profile_revision,
                unmodeled_activation_bytes,
            ));
        }
        if synthesized.is_empty() {
            *self.profile_error.borrow_mut() = excluded_profile_error;
            return VideoRungSelection::Undecidable;
        }
        if let Some(candidate) = synthesized
            .iter()
            .min_by_key(|candidate| candidate.2.peak_bytes())
        {
            self.refusal_phases
                .push((geometry, candidate.2.binding_phase()));
        }

        let candidates = synthesized
            .iter()
            .map(
                |(selection, evidence, _, basis, _, _, activation)| Candidate {
                    selection: *selection,
                    evidence,
                    basis: *basis,
                    // sc-22508: derived at the peak's construction site above, for BOTH lanes.
                    //
                    // The declaration is not an MLX privilege. A candle floor decomposes exactly as
                    // an MLX one does — `floor_phase_peaks` is lane-blind — and declaring the split
                    // is what makes the allowance track the term instead of the peak. What differs
                    // between the lanes is the FRACTION, and that difference lives where the
                    // measurement lives: `ladder_margin_policy::floor_envelope_allowance` charges
                    // MLX's measured allocator envelope (17%) and candle's deterministic accounting
                    // residual (2%). Withholding the declaration here so candle fell back to a
                    // whole-peak spread would have been choosing a margin by magnitude, which is
                    // exactly what E3 retires.
                    unmodeled_activation_bytes: *activation,
                },
            )
            .collect::<Vec<_>>();

        match crate::memory_strategy::select_strategy(
            RequestScope {
                resolved_route: self.identity.route,
                backend: self.identity.lane.as_key(),
                tier: self.identity.tier,
                mode: self.identity.mode,
                overlay: self.identity.overlay,
                geometry: memory_geometry,
            },
            self.contract,
            self.budget,
            &candidates,
        ) {
            Selection::Selected {
                selection,
                needed_gb,
                available_gb,
            } => {
                tracing::info!(
                    event = "video_memory_strategy_selected",
                    route = self.identity.route,
                    backend = self.identity.lane.as_key(),
                    strategy = ?selection.strategy,
                    request_frames = geometry.frames,
                    estimate_frames = memory_geometry.frames,
                    decode_pass_frames = geometry.decode_pass_frames,
                    decode_pass = ?geometry.decode_pass,
                    geometry_role = ?geometry.role,
                    // Recomputed for THIS geometry's selected rung, never cached: which phase
                    // binds is a geometry property and flips inside one model's envelope.
                    binding_phase = ?synthesized
                        .iter()
                        .find(|(candidate, ..)| *candidate == selection)
                        .map(|(_, _, peaks, ..)| peaks.binding_phase()),
                    curve_id = synthesized
                        .iter()
                        .find(|(candidate, ..)| *candidate == selection)
                        .and_then(|(_, _, _, _, curve_id, _, _)| *curve_id)
                        .unwrap_or("none"),
                    needed_gb,
                    available_gb,
                );
                let selected = synthesized
                    .iter()
                    .find(|(candidate, ..)| *candidate == selection)
                    .expect("the shared selector can only return a submitted video candidate");
                self.selections.push(VideoSelectedCandidate {
                    binding_geometry: geometry,
                    selection,
                    predicted_peak_bytes: selected.1.predicted_peak_bytes,
                    evidence_revision: selected
                        .4
                        .or(selected.5)
                        .unwrap_or(
                            if self.native_quant_request.is_some()
                                && self
                                    .contract
                                    .phase_facts
                                    .as_ref()
                                    .and_then(|phase| phase.native_quant.as_ref())
                                    .is_some()
                            {
                                "video-native-allocation-estimate-v1"
                            } else {
                                "video-estimate-floor-v1"
                            },
                        )
                        .to_owned(),
                });
                VideoRungSelection::Selected {
                    rung: rung_of(selection.strategy),
                    needed_gb,
                    available_gb,
                }
            }
            Selection::Reject {
                needed_gb,
                available_gb,
            } => VideoRungSelection::Reject {
                needed_gb,
                available_gb,
            },
            // No gradable candidate survived: never block without evidence.
            Selection::Unverified { .. } => VideoRungSelection::Undecidable,
        }
    }
}

/// What the video funnel does with the gate's verdict.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct VideoAdmissionOutcome {
    /// The per-request rung knobs to put on `GenerationRequest::memory`. `None` ⇒ leave the field
    /// exactly as it was before this gate existed (the provider's own defaults) — which is what
    /// [`VideoAdmission::NotRouted`], [`VideoAdmission::Undecidable`], and a selected
    /// [`StrategyRung::Resident`] all produce, so those paths are byte-identical to today.
    pub(crate) memory: Option<gen_core::GenerationMemory>,
    /// Exact selected contract/evidence handed to provider safety and request-scope lifecycle.
    /// Present for a contract-backed Resident selection too, even when `memory` is `None` to
    /// preserve the provider's historical request defaults.
    pub(crate) context: Option<MemoryRunContext>,
    /// The house-convention refusal, or `None` to run.
    pub(crate) refusal: Option<String>,
    /// Run-phase below-minimum memory warning (`SW-7420` / `E5`), populated when post-load
    /// admission admits a request whose live budget is below its resolved minimum.
    pub(crate) memory_warning: Option<sceneworks_core::admission::MemoryWarning>,
    /// The typed memory refusal behind `refusal`, when the request was refused for memory (its
    /// message is `refusal`), so the failed job records `admissionRefusal`.
    pub(crate) memory_refusal: Option<crate::admission::AdmissionRefusal>,
}

impl VideoAdmissionOutcome {
    fn refused(reason: impl Into<String>) -> Self {
        Self {
            refusal: Some(reason.into()),
            ..Self::default()
        }
    }

    /// Refused because `needed_bytes` do not fit the `available_bytes` of `lane`'s pool.
    fn refused_for_memory(
        lane: VideoLane,
        needed_bytes: u64,
        available_bytes: u64,
        message: String,
    ) -> Self {
        let domain = match lane {
            VideoLane::Mlx => crate::admission::BudgetDomain::UnifiedMemory,
            VideoLane::Candle => crate::admission::BudgetDomain::DeviceVram,
        };
        Self {
            memory_refusal: Some(
                crate::admission::AdmissionRefusal::insufficient_memory(
                    "video",
                    "",
                    crate::admission::AdmissionPhase::Run,
                    "video",
                    domain,
                    needed_bytes,
                    available_bytes,
                    0,
                    Vec::new(),
                    Vec::new(),
                )
                .with_message(message.clone()),
            ),
            refusal: Some(message),
            ..Self::default()
        }
    }

    /// The job error for this outcome's refusal, if it has one.
    pub(crate) fn refusal_error(&self) -> Option<crate::WorkerError> {
        let refusal = self.refusal.clone()?;
        Some(match &self.memory_refusal {
            Some(typed) => crate::admission::refusal_to_worker_error(typed.clone()),
            None => crate::WorkerError::InvalidPayload(refusal),
        })
    }
}

/// Resolved minimum memory for a video request from the anchor store (`SW-7420` / `MMA-4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedVideoMinimum {
    pub(crate) minimum_bytes: u64,
    pub(crate) basis: sceneworks_core::admission::EvidenceBasis,
    pub(crate) source_anchor_id: Option<String>,
}

fn video_minimum_query<'a>(
    request: &VideoAdmissionInputs<'a>,
) -> sceneworks_core::admission::VideoMinimumQuery<'a> {
    sceneworks_core::admission::VideoMinimumQuery {
        model_id: request.model_id,
        backend: match request.lane {
            VideoLane::Mlx => sceneworks_core::memory_anchor::AnchorBackend::Mlx,
            VideoLane::Candle => sceneworks_core::memory_anchor::AnchorBackend::Candle,
        },
        tier: crate::mlx_fit_gate::plan_tier_key(request.tier),
        width: request.width,
        height: request.height,
        frames: request.frames,
        mode: request.mode,
        transformer_variant: request.transformer_variant,
        decoder: request.decoder,
        overlay_bytes: request.overlay_bytes,
    }
}

/// Resolve the video request's catalog-only minimum from the active anchor store (packaged store
/// in production, or test-injected store via [`with_injected_exceeded_bound_store`]).
pub(crate) fn resolve_video_request_minimum(
    request: &VideoAdmissionInputs<'_>,
) -> Option<ResolvedVideoMinimum> {
    if !reference_identity_is_coherent(request.reference_shape, request.reference_count) {
        return None;
    }
    let store = exceeded_bound_store()?;
    let resolved = sceneworks_core::admission::resolve_video_minimum_from_store_with_manifest(
        store,
        &video_minimum_query(request),
        request.manifest_entry,
    )?;
    Some(ResolvedVideoMinimum {
        // Packaged anchors measure NAG-off jobs without the native continuity state.
        minimum_bytes: resolved
            .minimum_bytes
            .checked_add(request.continuity_bytes)?
            .saturating_add(request.nag_workspace_bytes),
        basis: if request.continuity_bytes > 0 {
            sceneworks_core::admission::EvidenceBasis::AnchorDerived
        } else {
            resolved.basis
        },
        source_anchor_id: Some(resolved.source_anchor_id),
    })
}

fn strategy_optimization_rank(strategy: MemoryStrategy) -> u8 {
    match strategy {
        MemoryStrategy::Resident => 0,
        MemoryStrategy::StagedResidency => 1,
        MemoryStrategy::BoundedDecode => 2,
        MemoryStrategy::BoundedAttention => 3,
        MemoryStrategy::BoundedTransformerResidency => 4,
    }
}

/// Ordering key for comparing how deeply optimized two valid [`MemorySelection`]s are:
/// deeper strategy > wider streaming scope (`Both` > `TextEncoder` > `Dit`) > smaller window /
/// decode tile / attention chunk.
fn selection_optimization_key(
    selection: &MemorySelection,
) -> (
    u8,
    gen_core::TransformerComponent,
    std::cmp::Reverse<u32>,
    std::cmp::Reverse<u32>,
    std::cmp::Reverse<u32>,
) {
    (
        strategy_optimization_rank(selection.strategy),
        selection.parameters.window_component(),
        std::cmp::Reverse(
            selection
                .parameters
                .transformer_window_size
                .unwrap_or(u32::MAX),
        ),
        std::cmp::Reverse(selection.parameters.decode_tile_edge.unwrap_or(u32::MAX)),
        std::cmp::Reverse(
            selection
                .parameters
                .attention_chunk_size
                .unwrap_or(u32::MAX),
        ),
    )
}

/// Select the cell's optimized composition (deepest valid strategy with widest streaming scope and
/// smallest bounded parameters) from `contract` (`SW-7420`, `D4`, `E5`, `E6`).
fn optimized_video_selection(
    contract: &MemoryProviderContract,
    tier: MemoryNumericTier,
) -> Option<MemorySelection> {
    video_estimate_selections(contract, tier)
        .into_iter()
        .filter(|selection| contract.validate_selection(selection).is_ok())
        .max_by_key(selection_optimization_key)
}

/// Total live budget available for a loaded video job's full peak (free headroom + already-resident
/// attributable bytes of this provider, capped by total capacity less operational reserve).
fn effective_total_video_budget_bytes(
    runtime: VideoRuntimeMemoryState,
    contract: Option<&MemoryProviderContract>,
) -> (u64, u64) {
    let attributable_resident_bytes = contract.map_or(0, |contract| {
        runtime
            .provider_resident_bytes
            .min(runtime.budget.committed_bytes)
            .min(contract.total_resident_bytes())
    });
    let cap = runtime
        .budget
        .total_bytes
        .saturating_sub(runtime.budget.reserved_headroom_bytes);
    let total_budget_bytes = runtime
        .budget
        .effective_bytes()
        .saturating_add(attributable_resident_bytes)
        .min(cap);
    (attributable_resident_bytes, total_budget_bytes)
}

/// Record the active job's memory context whenever a minimum exists (`SW-7420`, `E5`, `E12`).
fn record_video_minimum_guard_context(
    minimum: &ResolvedVideoMinimum,
    runtime: Option<VideoRuntimeMemoryState>,
    contract: Option<&MemoryProviderContract>,
) {
    let budget_bytes = runtime
        .map(|rt| effective_total_video_budget_bytes(rt, contract).1)
        .filter(|bytes| *bytes > 0);
    crate::memory_guard::record_active_job_memory_context(
        (minimum.minimum_bytes > 0).then_some(minimum.minimum_bytes),
        budget_bytes,
    );
}

/// Construct a Run-phase below-minimum warning when `total_budget_bytes < minimum.minimum_bytes`.
fn run_phase_memory_warning(
    request: &VideoAdmissionInputs<'_>,
    minimum: &ResolvedVideoMinimum,
    total_budget_bytes: u64,
) -> Option<sceneworks_core::admission::MemoryWarning> {
    if total_budget_bytes >= minimum.minimum_bytes {
        return None;
    }
    let (backend, domain) = match request.lane {
        VideoLane::Mlx => (
            "mlx",
            sceneworks_core::admission::BudgetDomain::UnifiedMemory,
        ),
        VideoLane::Candle => (
            "candle",
            sceneworks_core::admission::BudgetDomain::DeviceVram,
        ),
    };
    Some(sceneworks_core::admission::MemoryWarning::below_minimum(
        Some(request.model_id.to_owned()),
        Some(crate::mlx_fit_gate::plan_tier_key(request.tier).to_owned()),
        Some(backend.to_owned()),
        domain,
        minimum.minimum_bytes,
        minimum.basis,
        total_budget_bytes,
        sceneworks_core::admission::MemoryWarningPhase::Run,
    ))
}

/// Build an admitted [`VideoAdmissionOutcome`] selecting the provider's optimized composition
/// when the budget covers only the minimum (`D4`) or when a fail-open request runs below its
/// minimum (`E5`, `AC2`).
fn build_optimized_minimum_outcome(
    generator: &dyn gen_core::Generator,
    request: &VideoAdmissionInputs<'_>,
    contract: &MemoryProviderContract,
    runtime: VideoRuntimeMemoryState,
    minimum: &ResolvedVideoMinimum,
) -> VideoAdmissionOutcome {
    let (attributable_resident_bytes, total_budget_bytes) =
        effective_total_video_budget_bytes(runtime, Some(contract));
    crate::memory_guard::record_active_job_memory_context(
        (minimum.minimum_bytes > 0).then_some(minimum.minimum_bytes),
        (total_budget_bytes > 0).then_some(total_budget_bytes),
    );
    let memory_warning = run_phase_memory_warning(request, minimum, total_budget_bytes);
    let fallback = || VideoAdmissionOutcome {
        memory_warning: memory_warning.clone(),
        ..VideoAdmissionOutcome::default()
    };
    let Some(selection) = optimized_video_selection(contract, request.tier) else {
        return fallback();
    };
    let calibration = contract.calibration.as_ref();
    let optimization_authority = if selection.strategy.is_optimized() {
        gen_core::MemoryOptimizationAuthority::Estimated
    } else {
        gen_core::MemoryOptimizationAuthority::Resident
    };
    // `gen_core`'s `standard_memory_strategy_safety_check` rejects any context whose
    // `predicted_peak_bytes` exceeds `budget.effective_bytes()`. On D4 (`total_budget_bytes >=
    // minimum.minimum_bytes`), the unclipped incremental minimum fits `effective_bytes()`
    // naturally. On D8 / AC2 fail-open below-minimum warn-and-run paths, cap the context's
    // incremental demand to `runtime.budget.effective_bytes()` so the provider runs in its
    // optimized composition rather than turning the warning path into an engine `Unsupported`
    // failure, while `memory_guard` and `stamp_memory_strategy_rung_with_minimum` record the
    // exact unclipped `minimum.minimum_bytes`.
    let predicted_peak_bytes = minimum
        .minimum_bytes
        .saturating_sub(attributable_resident_bytes)
        .min(runtime.budget.effective_bytes());
    let mut context = MemoryRunContext {
        selection,
        optimization_authority,
        calibration_abi: calibration.map_or(gen_core::MEMORY_CALIBRATION_ABI, |id| id.abi),
        calibration_fingerprint: calibration
            .map(|id| id.fingerprint.clone())
            .unwrap_or_default(),
        load_shape: contract.load_shape,
        mode: crate::memory_strategy::memory_mode_from_mode_key(request.mode),
        has_reference: request.reference_count > 0,
        use_pid: false,
        has_phases: false,
        geometry: request.scope_geometry(),
        reference_resources: None,
        overlay: request.overlay.map(str::to_owned),
        budget: runtime.budget,
        predicted_peak_bytes,
        cache_state: runtime.cache_state,
        evidence_revision: format!(
            "video-minimum:{}:{}",
            minimum.basis.as_key(),
            minimum.source_anchor_id.as_deref().unwrap_or("none")
        ),
        low_res_start: None,
    };
    if let Some(planned) = request.planned {
        if context.overlay != planned.reservation.overlay {
            return fallback();
        }
        match generator.project_video_memory_context(
            &planned.reservation.plan,
            planned.request,
            &mut context,
        ) {
            Ok(true) => {}
            Ok(false) | Err(_) => return fallback(),
        }
    }
    if engine_declines_advisory_context(generator, &context).is_some() {
        return fallback();
    }
    VideoAdmissionOutcome {
        memory: contract.generation_memory(&selection),
        context: Some(context),
        refusal: None,
        memory_warning,
        memory_refusal: None,
    }
}

/// Admission for a route whose fully resident peak is priced at the request size from its two
/// anchors (SCAIL-2 bf16 on Candle): render fully resident when that fits, in the low-memory
/// composition when only that fits, and refuse otherwise. `None` for every other route.
///
/// The ladder cannot decide this one. Its floors come from the files' stored widths, which sit
/// about 12 GB below what the engine holds. A request whose low-memory context cannot be attached is
/// refused, because the engine would load everything for it.
fn admit_sized_resident_video(
    generator: &dyn gen_core::Generator,
    request: &VideoAdmissionInputs<'_>,
    minimum: Option<&ResolvedVideoMinimum>,
) -> Option<VideoAdmissionOutcome> {
    // Several characters have their own measured fit check.
    if request.lane != VideoLane::Candle || request.reference_count > 1 {
        return None;
    }
    let resident_bytes = sceneworks_core::admission::resolve_resident_video_peak_from_store(
        exceeded_bound_store()?,
        &video_minimum_query(request),
    )?
    .saturating_add(request.nag_workspace_bytes);
    let contract = generator.memory_strategy_contract();
    let refuse = |needed_bytes: u64, available_bytes: u64, reason: &str| {
        let gib = |bytes: u64| bytes as f64 / sceneworks_core::memory_anchor::BYTES_PER_GIB;
        VideoAdmissionOutcome::refused_for_memory(
            request.lane,
            needed_bytes,
            available_bytes,
            format!(
                "{} at {}x{}, {} frames needs ~{:.0} GB of free GPU VRAM, but ~{:.0} GB is \
                 available. {reason}",
                request.route,
                request.width,
                request.height,
                request.frames,
                gib(needed_bytes).ceil(),
                gib(available_bytes).floor(),
            ),
        )
    };
    let Some(runtime) = request.runtime else {
        // Only a published minimum lets a job past the load gate without room for the resident
        // render, so without one the load gate has already checked it.
        return Some(match minimum {
            Some(_) => VideoAdmissionOutcome::refused(format!(
                "{} could not read free GPU VRAM, so it cannot tell whether this render fits. \
                 Verify the NVIDIA driver and retry.",
                request.route
            )),
            None => VideoAdmissionOutcome::default(),
        });
    };
    let (_, budget_bytes) = effective_total_video_budget_bytes(runtime, contract);
    let outcome = if budget_bytes >= resident_bytes {
        crate::memory_guard::record_active_job_memory_context(
            Some(resident_bytes),
            Some(budget_bytes),
        );
        VideoAdmissionOutcome::default()
    } else {
        match minimum {
            Some(minimum) if budget_bytes >= minimum.minimum_bytes => {
                let optimized = contract
                    .filter(|_| request.allows_minimum_fallback())
                    .map(|contract| {
                        build_optimized_minimum_outcome(
                            generator, request, contract, runtime, minimum,
                        )
                    })
                    .filter(|outcome| {
                        outcome
                            .context
                            .as_ref()
                            .is_some_and(|context| context.selection.strategy.is_optimized())
                    });
                optimized.unwrap_or_else(|| {
                    refuse(
                        resident_bytes,
                        budget_bytes,
                        "The low-memory mode is not available for this request.",
                    )
                })
            }
            Some(minimum) => refuse(
                minimum.minimum_bytes,
                budget_bytes,
                "This is the low-memory figure. Free some GPU memory and retry.",
            ),
            None => refuse(
                resident_bytes,
                budget_bytes,
                "Render at a smaller size, or free some GPU memory and retry.",
            ),
        }
    };
    tracing::info!(
        event = "video_sized_resident_admission",
        route = request.route,
        resident_bytes,
        minimum_bytes = minimum.map(|minimum| minimum.minimum_bytes),
        budget_bytes,
        cache_state = ?runtime.cache_state,
        strategy = ?outcome.context.as_ref().map(|context| context.selection.strategy),
        refused = outcome.refusal.is_some(),
    );
    Some(outcome)
}

/// Route one video generation through the video gate and turn its verdict into per-request rung
/// knobs (sc-18814). The video lane's counterpart to the image lane's
/// `mlx_fit_gate::evaluate_request`, and deliberately at the same position: after the load, before
/// `generate`.
///
/// # The non-regression guard on floor refusal
///
/// A floor-only refusal here can only fire on a job that already cleared the PRE-load gate
/// (`mlx_fit_gate::apply_residency_policy` → `too_big_error`), because that gate runs first on the
/// cold-load path. The ladder is a superset of that gate's two rungs; suppressing the estimate-only
/// margin band preserves the established behavior. [`refusal_is_a_margin_artifact`] deliberately
/// excludes fitted peaks above that floor, so an applicable measured curve can still make a real,
/// geometry-dependent refusal.
///
/// The pinned provider bundle owns the contract and decode profile. Absence remains a fail-open
/// state; callers must never synthesize a compatibility contract because that could manufacture a
/// refusal for a carrier the provider has not promised to execute.
pub(crate) fn admit_video_generation(
    generator: &dyn gen_core::Generator,
    request: VideoAdmissionInputs<'_>,
) -> VideoAdmissionOutcome {
    admit_video_generation_with_curves_and_profiles(
        generator,
        request,
        sceneworks_core::video_memory_curves::packaged_video_memory_curves(),
        packaged_video_decode_profile,
        packaged_video_encode_profile,
        true,
    )
}

/// Why the loaded provider refuses this advisory run context, or `None` when it accepts it
/// (sc-22738).
///
/// # The hazard this closes
///
/// A `Resident` context modifies nothing about the render: it carries the selected contract and
/// evidence receipt so provider safety and telemetry can name what was admitted. But
/// [`crate::memory_strategy::generate_with_scope`] turns any
/// [`gen_core::MemorySafetyDecision::Reject`] into a hard `Error::Unsupported` before the engine
/// generates anything, so attaching a context a provider refuses converts a shipped, working render
/// into a job failure. Pinned MLX video providers may refuse whole request shapes by name —
/// SCAIL-2 admits only `animation`/`replacement` at one reference — and until this epic packaged no video
/// evidence for them, so admission never built a context and the refusal was unreachable. Landing
/// anchors and bounds makes it reachable on `text_to_video`.
///
/// # Why the provider's own declaration is the source
///
/// [`gen_core::Generator::memory_strategy_safety_check`] is the exact declaration
/// `generate_with_scope` already consults, resolved through each provider's registered strategy, so
/// asking it here can never disagree with the gate that would refuse the render. There is no
/// hard-coded model list, and a provider that widens its accepted shapes at a future pin widens
/// this guard with it.
///
/// # Why the rung knobs go with it
///
/// The caller drops `memory` together with the context, so a refused shape reaches the engine with
/// the input it received before the video gate existed. Keeping an optimized `GenerationMemory`
/// block without its request scope is the exact state `generate_with_scope` already refuses, and a
/// provider that will not accept a shape's context has not promised that shape an optimized rung
/// either — so declining the rung is the conservative reading of its own declaration, not a
/// weakening of it. The residual risk is a request that only fit at the optimized rung now running
/// resident; the pre-load fit gate still governs that load, and a runtime refusal is strictly
/// better than the unconditional `Unsupported` this path returns today.
fn engine_declines_advisory_context(
    generator: &dyn gen_core::Generator,
    context: &MemoryRunContext,
) -> Option<String> {
    match generator.memory_strategy_safety_check(context) {
        gen_core::MemorySafetyDecision::Accept => None,
        gen_core::MemorySafetyDecision::Reject { reason } => Some(reason),
    }
}

/// Whether a request's reference identity is usable: a named carrier, `none` exactly when nothing
/// counts. Admission abstains on anything else — and on native H3 CUDA that abstention is a refusal
/// before any tensor loads — so every caller building [`VideoAdmissionInputs`] must produce a
/// coherent pair (SW-6062).
pub(crate) fn reference_identity_is_coherent(shape: &str, count: u32) -> bool {
    !shape.trim().is_empty() && (shape == "none") == (count == 0)
}

/// Whether a request has sealed packaged evidence before the worker pays for a live-memory probe.
/// This is deliberately independent of the post-load budget: an unsupported mode/shape/rate must
/// preserve direct generation even when that platform's budget probe would itself fail.
pub(crate) fn packaged_video_evidence_covers_request(
    generator: &dyn gen_core::Generator,
    request: &VideoAdmissionInputs<'_>,
) -> bool {
    if !reference_identity_is_coherent(request.reference_shape, request.reference_count) {
        return false;
    }
    let Some(contract) = generator.memory_strategy_contract() else {
        return false;
    };
    // Native allocation facts are an ESTIMATOR, not packaged measured evidence. They still
    // supply a request-scoped demand basis and must reach the same live-budget/ladder path.
    // Other providers (None) retain their existing abstention behavior.
    request.planned.is_some_and(|planned| planned.provider_tier.is_some())
        || (request.native_quant_request.is_some()
        && contract
            .phase_facts
            .as_ref()
            .and_then(|phase| phase.native_quant.as_ref())
            .is_some())
        || curve_evidence_covers_request(
        sceneworks_core::video_memory_curves::packaged_video_memory_curves(),
        contract,
        request,
    ) || anchor_evidence_covers_request(
        sceneworks_core::memory_anchor::packaged_memory_anchors(),
        contract,
        request,
    )
    // A MEASURED LOWER BOUND is sealed packaged evidence too (sc-22738). It prices nothing, so it
    // adds no candidate to the ladder — but it is the reason the worker must pay for the live
    // budget probe, and the reason this gate must not abstain. A cell with no anchor and no curve
    // answered false here, the caller never probed the budget, admission returned `default()` —
    // abstain — and a request the host had already been unable to finish was admitted again. With
    // the bound packaged, the request reaches [`exceeded_bound_refusal`] with a real budget in hand.
    //
    // THE SIDE EFFECT, NAMED: on a host the bound does NOT refuse, the request now also reaches the
    // ladder instead of abstaining, so the weights-plus-headroom floor gets a say where it
    // previously had none. That is the correct posture for a cell known to run large — and it is
    // bounded in practice, because a host big enough to carry the bound clears that floor with room
    // to spare, and `refusal_is_a_margin_artifact` still suppresses a floor refusal inside the
    // estimate band. It applies ONLY to a coordinate at or above a stopped geometry on the stopped
    // identity: every other request on the same model is untouched, including reference-carrying
    // surfaces, whose reference count no reference-free bound matches.
    || binding_exceeded_bound(contract, request).is_some()
}

/// The anchor store the bound lookup reads: the packaged one, or a fixture a focused test has
/// injected. Same shape as `vram_gate::tests::with_injected_anchor_store`, and the reason is the
/// same: the refusal must be graded through its PRODUCTION path, on a store whose contents the
/// test states, rather than through a parallel copy of the predicate.
fn exceeded_bound_store() -> Option<&'static sceneworks_core::memory_anchor::MemoryAnchorStore> {
    #[cfg(test)]
    if let Some(store) = INJECTED_EXCEEDED_BOUND_STORE.with(std::cell::Cell::get) {
        return Some(store);
    }
    sceneworks_core::memory_anchor::packaged_memory_anchors()
}

#[cfg(test)]
thread_local! {
    static INJECTED_EXCEEDED_BOUND_STORE: std::cell::Cell<
        Option<&'static sceneworks_core::memory_anchor::MemoryAnchorStore>,
    > = const { std::cell::Cell::new(None) };
}

/// Test seam (sc-22738): run `body` with `store` standing in for the packaged anchor store
/// wherever the measured-lower-bound lookup reads it.
#[cfg(test)]
pub(crate) fn with_injected_exceeded_bound_store<T>(
    store: sceneworks_core::memory_anchor::MemoryAnchorStore,
    body: impl FnOnce() -> T,
) -> T {
    let leaked: &'static _ = Box::leak(Box::new(store));
    INJECTED_EXCEEDED_BOUND_STORE.with(|cell| cell.set(Some(leaked)));
    let outcome = body();
    INJECTED_EXCEEDED_BOUND_STORE.with(|cell| cell.set(None));
    outcome
}

/// The binding measured lower bound for this request, or `None` (sc-22738).
///
/// GENERIC BY CONSTRUCTION. Nothing here names a model: the identity is the same conjunction every
/// anchor lookup uses, so any cell a footprint hard stop has ever bounded refuses through this one
/// path.
fn binding_exceeded_bound<'a>(
    contract: &MemoryProviderContract,
    request: &VideoAdmissionInputs<'a>,
) -> Option<&'static sceneworks_core::memory_anchor::ExceededBound> {
    use sceneworks_core::memory_anchor::ExceededBoundQuery;

    let backend = match request.lane {
        VideoLane::Mlx => sceneworks_core::memory_anchor::AnchorBackend::Mlx,
        VideoLane::Candle => sceneworks_core::memory_anchor::AnchorBackend::Candle,
    };
    exceeded_bound_store()?.binding_exceeded_bound(ExceededBoundQuery {
        model_id: request.model_id,
        // Production has resolved both, so it states both: see `ExceededBoundQuery`.
        model_family: Some(request.model_family),
        route: Some(request.route),
        provider: contract.provider_id.as_str(),
        backend,
        tier: crate::mlx_fit_gate::plan_tier_key(request.tier),
        transformer_variant: request.transformer_variant,
        decoder: request.decoder,
        mode: request.mode,
        overlay: request.overlay,
        reference_count: request.reference_count,
        width: request.width,
        height: request.height,
        frames: request.frames,
    })
}

/// The pre-load refusal a measured lower bound owns (sc-22738, epic 22723 E4), or `None` when the
/// host can carry the bound.
///
/// WHY THIS RUNS AHEAD OF THE LADDER, AND WHY IT IS NOT A LADDER CANDIDATE. Every other candidate
/// in this module is an ESTIMATE — a fitted curve, an anchor derivation, a weights-plus-headroom
/// floor — graded behind an estimate margin and subject to
/// [`refusal_is_a_margin_artifact`]'s suppression, which exists precisely so an estimate cannot
/// manufacture a refusal inside its own error band. A bound is not an estimate: it is a footprint
/// a process on a real host actually reached before it had to be killed. There is no error band to
/// forgive and no margin artifact to suppress, so it decides on its own terms, before any of that
/// machinery runs, and an ANALYTIC estimate for the same cell is simply outranked — the derivation
/// never gets to price a request the measurement has already ruled out.
///
/// It is also, deliberately, the ONLY thing a bound does. It widens no envelope, feeds no
/// derivation and publishes no peak: an inequality is not a decomposition, and pretending otherwise
/// would put a number the measurement never produced into the estimate path.
fn exceeded_bound_refusal(
    contract: &MemoryProviderContract,
    request: &VideoAdmissionInputs<'_>,
    runtime: VideoRuntimeMemoryState,
) -> Option<VideoAdmissionOutcome> {
    let bound = binding_exceeded_bound(contract, request)?;
    let budget = runtime.budget;
    // The byte-exact form of `Budget::effective_gb`: the live pool plus what is reclaimable, less
    // the operational reserve, capped by the physical ceiling less that same reserve. Stated in
    // bytes rather than routed through the f64 GiB form because the comparison below is against a
    // measured byte count, and a bound must not be forgiven by a rounding step.
    let available = budget.total_bytes.saturating_sub(budget.committed_bytes);
    let effective_bytes = available
        .saturating_add(budget.reclaimable_bytes)
        .saturating_sub(budget.reserved_headroom_bytes)
        .min(
            budget
                .total_bytes
                .saturating_sub(budget.reserved_headroom_bytes),
        );
    let required_bytes = bound.required_bytes(request.headroom_bytes);
    if !bound.refuses_host(budget.total_bytes, effective_bytes, request.headroom_bytes) {
        return None;
    }
    tracing::warn!(
        event = "video_memory_exceeded_bound_refusal",
        route = request.route,
        backend = request.lane.as_key(),
        bound = %bound.id,
        observed_footprint_bytes = bound.observed_footprint_bytes,
        headroom_bytes = request.headroom_bytes,
        required_bytes,
        effective_bytes,
        width = request.width,
        height = request.height,
        frames = request.frames,
        "refusing before load: this coordinate has a measured lower bound this host cannot carry"
    );
    let gib = |bytes: u64| bytes as f64 / sceneworks_core::memory_anchor::BYTES_PER_GIB;
    let message = format!(
        "{} at {}x{}x{} has already been measured as too large for a machine this size. A run of \
         this exact model, tier and clip shape reached {:.1} GiB of memory at {}x{}x{} on a \
         {:.0} GiB host without finishing, and had to be stopped to keep that machine alive ({}); \
         it needs at least {:.1} GiB, and this host has {:.0} GiB with {:.1} GiB free. That is a \
         measurement rather than an estimate, so the render is refused before it loads instead of \
         after it has taken the machine down. Reduce the resolution or the clip length, or run it \
         on a larger machine.",
        request.route,
        request.width,
        request.height,
        request.frames,
        gib(bound.observed_footprint_bytes),
        bound.geometry.width,
        bound.geometry.height,
        bound.geometry.frames,
        gib(bound.host_memory_bytes),
        bound.id,
        gib(required_bytes),
        gib(budget.total_bytes),
        gib(effective_bytes),
    );
    Some(VideoAdmissionOutcome::refused_for_memory(
        request.lane,
        required_bytes,
        effective_bytes,
        message,
    ))
}

/// Whether the packaged anchor store carries the measured anchor this request's
/// `(model, tier, lane, transformer variant, decoder)` coordinate derives from (sc-22507) — the
/// axes optional, so an axis-free video route resolves its axis-free anchor (sc-22736).
/// Coverage is identity-only — no geometry hull — so a never-measured `(geometry, frames)` request
/// still reaches the ladder and its anchor-derived candidate instead of bypassing the gate.
///
/// This mirrors [`anchor_derived_phase_peaks`]'s identity guards exactly — and, like it, asks no
/// currency question (sc-22738): a gate that closed across a moved loader closure would abstain
/// from a request the derivation still prices.
fn anchor_evidence_covers_request(
    anchors: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>,
    contract: &MemoryProviderContract,
    request: &VideoAdmissionInputs<'_>,
) -> bool {
    let Some(anchors) = anchors else {
        return false;
    };
    let backend = match request.lane {
        VideoLane::Mlx => sceneworks_core::memory_anchor::AnchorBackend::Mlx,
        VideoLane::Candle => sceneworks_core::memory_anchor::AnchorBackend::Candle,
    };
    // Same identity conjuncts as `anchor_derived_phase_peaks`, including the conditioning surface
    // graded against the anchor's own record (sc-22736) and the optional pipeline axes.
    anchors
        .video_anchor_for(
            request.model_id,
            backend,
            crate::mlx_fit_gate::plan_tier_key(request.tier),
            request.transformer_variant,
            request.decoder,
        )
        .is_some_and(|anchor| {
            anchor.model_family == request.model_family
                && anchor.mode == request.mode
                && anchor.route == request.route
                && anchor.provider == contract.provider_id
                && anchor.overlay.as_deref() == request.overlay
                && anchor.reference_count == request.reference_count
        })
}

/// Test seam for exact fixture contracts/curves. Production always calls
/// [`admit_video_generation`] and therefore consumes only the validated packaged bundle.
#[cfg(test)]
fn admit_video_generation_with_curves(
    generator: &dyn gen_core::Generator,
    request: VideoAdmissionInputs<'_>,
    curves: Option<&VideoMemoryCurveBundle>,
) -> VideoAdmissionOutcome {
    admit_video_generation_with_curves_and_profiles(
        generator,
        request,
        curves,
        no_video_decode_profile,
        no_video_encode_profile,
        false,
    )
}

fn admit_video_generation_with_curves_and_profiles(
    generator: &dyn gen_core::Generator,
    request: VideoAdmissionInputs<'_>,
    curves: Option<&VideoMemoryCurveBundle>,
    decode_profile: VideoDecodeProfileResolver,
    encode_profile: VideoEncodeProfileResolver,
    require_request_evidence: bool,
) -> VideoAdmissionOutcome {
    if !reference_identity_is_coherent(request.reference_shape, request.reference_count) {
        return VideoAdmissionOutcome::default();
    }
    let resolved_minimum = resolve_video_request_minimum(&request);
    if let Some(outcome) =
        admit_sized_resident_video(generator, &request, resolved_minimum.as_ref())
    {
        return outcome;
    }
    let contract = generator.memory_strategy_contract();
    let has_native_facts = contract
        .and_then(|contract| contract.phase_facts.as_ref())
        .and_then(|facts| facts.native_quant.as_ref())
        .is_some();
    let native_cuda = request.lane == VideoLane::Candle && has_native_facts;
    let provider_routed = request.native_quant_request.is_some() && has_native_facts;
    let native_priced = native_cuda || provider_routed;
    if require_request_evidence && !packaged_video_evidence_covers_request(generator, &request) {
        // sc-22512 (epic 22505, E8): missing evidence abstains — absence never blocks, it only
        // withholds a sharper estimate, and runtime catching (E6) is the failure posture if the
        // request turns out too large.
        // SW-7420 (MMA-4 / E5 / AC2): when a minimum exists on this fail-open branch, record the
        // active job memory context unconditionally; for non-fail-closed, non-replay-pinned
        // requests whose live budget cannot hold either the minimum or resident weights + headroom,
        // run in the optimized composition instead of leaving the request unconfigured.
        if let Some(ref min) = resolved_minimum {
            record_video_minimum_guard_context(min, request.runtime, contract);
            if let Some(runtime) = request.runtime {
                let (_, total_budget_bytes) = effective_total_video_budget_bytes(runtime, contract);
                if let Some(contract) = contract {
                    let resident_need_bytes = contract
                        .total_resident_bytes()
                        .saturating_add(request.headroom_bytes);
                    if !native_priced
                        && request.allows_minimum_fallback()
                        && (total_budget_bytes < min.minimum_bytes
                            || total_budget_bytes < resident_need_bytes)
                    {
                        return build_optimized_minimum_outcome(
                            generator, &request, contract, runtime, min,
                        );
                    }
                }
                return VideoAdmissionOutcome {
                    memory_warning: (!native_cuda)
                        .then(|| run_phase_memory_warning(&request, min, total_budget_bytes))
                        .flatten(),
                    ..VideoAdmissionOutcome::default()
                };
            }
        }
        return VideoAdmissionOutcome::default();
    }
    // Provider safety requires a same-moment post-load budget snapshot. A pre-load total-only probe
    // cannot describe unrelated committed bytes or credit already-resident provider bytes exactly
    // once, so a lane without this snapshot fails open instead of forging a context.
    let Some(runtime) = request.runtime else {
        if let Some(ref min) = resolved_minimum {
            record_video_minimum_guard_context(min, None, contract);
        }
        return VideoAdmissionOutcome::default();
    };
    // No provider contract ⇒ no declared rungs ⇒ nothing for the ladder to select between. Fail
    // open, exactly as `mlx_fit_gate` does when a generator publishes no contract.
    let Some(contract) = contract else {
        if let Some(ref min) = resolved_minimum {
            record_video_minimum_guard_context(min, Some(runtime), None);
            let (_, total_budget_bytes) = effective_total_video_budget_bytes(runtime, None);
            return VideoAdmissionOutcome {
                memory_warning: run_phase_memory_warning(&request, min, total_budget_bytes),
                ..VideoAdmissionOutcome::default()
            };
        }
        return VideoAdmissionOutcome::default();
    };
    let (attributable_resident_bytes, total_budget_bytes) =
        effective_total_video_budget_bytes(runtime, Some(contract));
    let budget_covers_minimum = resolved_minimum
        .as_ref()
        .is_some_and(|min| total_budget_bytes >= min.minimum_bytes);
    // sc-22738: a measured lower bound this host cannot carry refuses HERE — with the contract and
    // the live budget resolved, and before a single estimate is priced. See
    // [`exceeded_bound_refusal`] for why a measurement decides ahead of the ladder rather than
    // inside it. Under D4 (`SW-7420`), once a request has a minimum and the live budget covers it
    // (and the request is not exact-replay pinned), admission does not refuse for memory at any
    // phase.
    if !budget_covers_minimum || request.exact_replay_pinned {
        if let Some(refused) = exceeded_bound_refusal(contract, &request, runtime) {
            return refused;
        }
    }
    let mut selector = LadderVideoSelector::with_profiles(
        VideoRequestIdentity {
            model_id: request.model_id,
            model_family: request.model_family,
            route: request.route,
            mode: request.mode,
            reference_count: request.reference_count,
            reference_shape: request.reference_shape,
            overlay: request.overlay,
            fps: request.fps,
            lane: request.lane,
            tier: request.tier,
            transformer_variant: request.transformer_variant,
            decoder: request.decoder,
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        },
        contract,
        runtime.selector_budget(),
        request.headroom_bytes,
        attributable_resident_bytes,
        curves,
        decode_profile,
    );
    selector.encode_profile = encode_profile;
    selector.continuity_bytes = request.continuity_bytes;
    selector.native_quant_request = request.native_quant_request;
    selector.planned = request
        .planned
        .map(|planned| (planned.reservation, runtime.load_policy));
    let verdict = if provider_routed
        || sceneworks_core::video_request::video_admission_surface(request.model_id, request.lane)
            .routed
    {
        sceneworks_core::video_request::video_admission_for_geometries(
            request.model_id,
            request.geometries().iter().copied(),
            &mut selector,
        )
    } else {
        sceneworks_core::video_request::VideoAdmission::NotRouted
    };
    if let Some(error) = selector.accounting_error {
        return VideoAdmissionOutcome::refused(error);
    }
    if let Some(error) = selector.profile_error.into_inner() {
        return VideoAdmissionOutcome::refused(error);
    }
    let resident_floors = selector.resident_floors;
    let selections = selector.selections;
    let refusal_phases = selector.refusal_phases;
    match verdict {
        sceneworks_core::video_request::VideoAdmission::NotRouted
        | sceneworks_core::video_request::VideoAdmission::Undecidable => {
            if let Some(ref min) = resolved_minimum {
                record_video_minimum_guard_context(min, Some(runtime), Some(contract));
                let resident_need_bytes = contract
                    .total_resident_bytes()
                    .saturating_add(request.headroom_bytes);
                if !native_priced
                    && request.allows_minimum_fallback()
                    && (total_budget_bytes < min.minimum_bytes
                        || total_budget_bytes < resident_need_bytes)
                {
                    return build_optimized_minimum_outcome(
                        generator, &request, contract, runtime, min,
                    );
                }
                return VideoAdmissionOutcome {
                    memory_warning: (!native_cuda)
                        .then(|| run_phase_memory_warning(&request, min, total_budget_bytes))
                        .flatten(),
                    ..VideoAdmissionOutcome::default()
                };
            }
            VideoAdmissionOutcome::default()
        }
        sceneworks_core::video_request::VideoAdmission::Admitted { rung, geometry, .. } => {
            let selected = selections.iter().find(|candidate| {
                candidate.binding_geometry == geometry
                    && rung_of(candidate.selection.strategy) == rung
            });
            let Some(selected) = selected else {
                tracing::error!(
                    event = "video_memory_selection_lost",
                    route = request.route,
                    ?rung,
                    ?geometry,
                    "the binding video selection was absent from the selector transcript"
                );
                return VideoAdmissionOutcome::default();
            };
            // SW-7420 (E5): when post-load admission admits below the resolved minimum on a
            // non-replay-pinned request and the selected composition is less optimized than the
            // cell's optimized composition, switch to the optimized composition (and carry the
            // Run-phase warning).
            if let Some(ref min) = resolved_minimum {
                if !native_priced && !budget_covers_minimum && request.allows_minimum_fallback() {
                    let should_switch = optimized_video_selection(contract, request.tier)
                        .is_some_and(|opt| {
                            selection_optimization_key(&selected.selection)
                                < selection_optimization_key(&opt)
                        });
                    if should_switch {
                        let optimized = build_optimized_minimum_outcome(
                            generator, &request, contract, runtime, min,
                        );
                        if optimized.context.is_some() {
                            return optimized;
                        }
                    }
                }
            }
            let memory_warning = resolved_minimum
                .as_ref()
                .and_then(|min| run_phase_memory_warning(&request, min, total_budget_bytes));
            let calibration = contract.calibration.as_ref();
            // Video candidates are fitted-curve or floor syntheses graded behind the shared
            // estimate margin, and the selector transcript keeps no per-candidate measured-cell
            // basis — so no optimized video selection may claim Calibrated authority here.
            let optimization_authority = if selected.selection.strategy.is_optimized() {
                gen_core::MemoryOptimizationAuthority::Estimated
            } else {
                gen_core::MemoryOptimizationAuthority::Resident
            };
            let mut context = MemoryRunContext {
                selection: selected.selection,
                optimization_authority,
                calibration_abi: calibration.map_or(gen_core::MEMORY_CALIBRATION_ABI, |id| id.abi),
                calibration_fingerprint: calibration
                    .map(|id| id.fingerprint.clone())
                    .unwrap_or_default(),
                load_shape: contract.load_shape,
                mode: crate::memory_strategy::memory_mode_from_mode_key(request.mode),
                has_reference: request.reference_count > 0,
                use_pid: false,
                // Phase-resolved evidence is not a multi-phase request modifier. LTX's canonical
                // reference-free T2V scope carries this false.
                has_phases: false,
                // Provider safety needs the ACTUAL request geometry even when the interior
                // single-pass cap supplied the binding peak and selection.
                geometry: request.scope_geometry(),
                reference_resources: None,
                overlay: request.overlay.map(str::to_owned),
                budget: runtime.budget,
                predicted_peak_bytes: selected.predicted_peak_bytes,
                cache_state: runtime.cache_state,
                evidence_revision: selected.evidence_revision.clone(),
                low_res_start: None,
            };
            tracing::info!(
                event = "video_memory_context_built",
                route = request.route,
                cache_state = ?runtime.cache_state,
                load_policy = ?runtime.load_policy,
                incremental_predicted_peak_bytes = selected.predicted_peak_bytes,
                attributable_resident_bytes,
                binding_frames = selected.binding_geometry.estimate_frames(),
                request_frames = request.frames,
            );
            if let Some(planned) = request.planned {
                // The incoming overlay includes the worker's ordered carrier seal, computed from
                // the same request the provider is about to project. The provider may translate
                // the evidence identity, but it must preserve the actual admission decision.
                // This is the immutable pre-load product receipt, including SCAIL source pixels.
                if context.overlay != planned.reservation.overlay {
                    return VideoAdmissionOutcome::refused(
                        "video scope crossed its priced overlay",
                    );
                }
                let mut admitted = context.clone();
                match generator.project_video_memory_context(
                    &planned.reservation.plan,
                    planned.request,
                    &mut context,
                ) {
                    Ok(false) if planned.provider_tier.is_some() => {
                        return VideoAdmissionOutcome::refused(
                            "the loaded provider declined the video policy it declared eligible",
                        );
                    }
                    Ok(false) => {
                        return VideoAdmissionOutcome {
                            memory_warning,
                            ..VideoAdmissionOutcome::default()
                        };
                    }
                    Err(error) => return VideoAdmissionOutcome::refused(error.to_string()),
                    Ok(true) => {}
                }
                // The provider can translate the catalog task and source receipt. All other
                // fields are the decision already taken by admission, including optional
                // reference and transition facts and the selected calibration fingerprint.
                admitted.mode.clone_from(&context.mode);
                admitted.overlay.clone_from(&context.overlay);
                admitted
                    .evidence_revision
                    .clone_from(&context.evidence_revision);
                if context != admitted {
                    return VideoAdmissionOutcome::refused(format!("{} provider projection changed the admitted video geometry, policy or budget", request.route));
                }
            }
            if let Some(reason) = engine_declines_advisory_context(generator, &context) {
                if request
                    .planned
                    .is_some_and(|planned| planned.provider_tier.is_some())
                {
                    return VideoAdmissionOutcome::refused(reason);
                }
                tracing::info!(
                    event = "video_memory_context_declined_by_provider",
                    route = request.route,
                    mode = request.mode,
                    reference_count = request.reference_count,
                    reason,
                    "the loaded provider's declared strategy does not accept this request shape; \
                     handing the engine its own load-time defaults instead of a context it refuses"
                );
                if native_cuda {
                    return VideoAdmissionOutcome::refused(format!(
                        "H3 CUDA source cannot execute the selected memory configuration: {reason}. No tensor execution started; choose a supported residency/window configuration."
                    ));
                }
                return VideoAdmissionOutcome {
                    memory_warning,
                    ..VideoAdmissionOutcome::default()
                };
            }
            let total_minimum_bytes = resolved_minimum.as_ref().map_or_else(
                || {
                    context
                        .predicted_peak_bytes
                        .saturating_add(attributable_resident_bytes)
                },
                |min| min.minimum_bytes,
            );
            let total_budget_bytes = context
                .budget
                .effective_bytes()
                .saturating_add(attributable_resident_bytes)
                .min(context.budget.total_bytes);
            crate::memory_guard::record_active_job_memory_context(
                (total_minimum_bytes > 0).then_some(total_minimum_bytes),
                (total_budget_bytes > 0).then_some(total_budget_bytes),
            );
            VideoAdmissionOutcome {
                memory: contract.generation_memory(&selected.selection),
                context: Some(context),
                refusal: None,
                memory_warning,
                ..VideoAdmissionOutcome::default()
            }
        }
        sceneworks_core::video_request::VideoAdmission::Refused {
            message,
            needed_gb,
            available_gb,
            geometry,
        } => {
            // SW-7420 (MMA-4 / D4 / E5 / E6): when a minimum exists and the live budget covers it
            // (and the request is not exact-replay pinned), admission can select the optimized
            // composition within the minimum. Native source allocation and request facts remain
            // authoritative for H3; a catalog minimum cannot override their refusal.
            if let Some(ref min) = resolved_minimum {
                if !native_priced && budget_covers_minimum && request.allows_minimum_fallback() {
                    tracing::info!(
                        event = "video_memory_admitted_at_minimum",
                        route = request.route,
                        backend = request.lane.as_key(),
                        minimum_bytes = min.minimum_bytes,
                        total_budget_bytes,
                        basis = min.basis.as_key(),
                        "live budget covers the resolved video minimum; selecting the optimized \
                         composition instead of refusing (D4 / E5)"
                    );
                    return build_optimized_minimum_outcome(
                        generator, &request, contract, runtime, min,
                    );
                }
            }
            let refused_for_memory = |message: String| {
                let (needed, available) =
                    crate::admission::gib_pair_to_exact_bytes(needed_gb, available_gb);
                VideoAdmissionOutcome::refused_for_memory(request.lane, needed, available, message)
            };
            if native_cuda {
                let phase = refusal_phases
                    .iter()
                    .find_map(|(graded, phase)| (*graded == geometry).then_some(phase))
                    .map_or("unknown", |phase| match phase {
                        VideoBindingPhase::Conditioning => "conditioning",
                        VideoBindingPhase::Denoise => "denoise",
                        VideoBindingPhase::Decode => "decode",
                    });
                return refused_for_memory(format!("{message} Limiting pool: GPU; phase: {phase}. No supported residency/window configuration fits this request. Free GPU memory, reduce resolution or frame count, or use a GPU with more memory."));
            }
            let Some((resident_floor_bytes, resident_floor_activation_bytes)) = resident_floors
                .iter()
                .find_map(|(graded, bytes, activation)| {
                    (*graded == geometry).then_some((*bytes, *activation))
                })
            else {
                tracing::error!(
                    event = "video_memory_resident_floor_lost",
                    route = request.route,
                    ?geometry,
                    "the binding refusal was absent from the resident floor transcript"
                );
                return refused_for_memory(message);
            };
            // This scope check is load-bearing on fitted curves: a measured phase peak may exceed
            // the resident weights floor, in which case the refusal is real and must survive.
            if request.continuity_bytes == 0
                && refusal_is_a_margin_artifact(
                    needed_gb,
                    resident_floor_bytes,
                    crate::memory_strategy::floor_admitted_peak_bytes(
                        contract.backend.backend_kind(),
                        resident_floor_bytes,
                        // The term the resident candidate ITSELF declared, carried out of the selector
                        // rather than reconstructed here (sc-22508). Reconstructing it from
                        // `request.headroom_bytes` was wrong for exactly the peaks that matter: a
                        // provider decode profile raises the peak above weights+headroom, and a warm
                        // resident credit lowers it, so the mirror and production could disagree on the
                        // graded ceiling with nothing to catch it.
                        resident_floor_activation_bytes,
                    ),
                    runtime.selector_budget().and_then(Budget::effective_gb),
                )
            {
                tracing::info!(
                    event = "video_memory_strategy_refusal_suppressed",
                    route = request.route,
                    backend = request.lane.as_key(),
                    frames = request.frames,
                    needed_gb,
                    resident_floor_bytes,
                    "ladder rejected inside the estimate-margin band on a peak that IS the \
                     weights+headroom floor; the unwidened floor still fits, so the pre-existing \
                     load gate keeps owning refusal (sc-18814)"
                );
                if let Some(ref min) = resolved_minimum {
                    record_video_minimum_guard_context(min, Some(runtime), Some(contract));
                    if !native_priced
                        && request.allows_minimum_fallback()
                        && optimized_video_selection(contract, request.tier)
                            .is_some_and(|sel| sel.strategy.is_optimized())
                    {
                        return build_optimized_minimum_outcome(
                            generator, &request, contract, runtime, min,
                        );
                    }
                    return VideoAdmissionOutcome {
                        memory_warning: run_phase_memory_warning(&request, min, total_budget_bytes),
                        ..VideoAdmissionOutcome::default()
                    };
                }
                return VideoAdmissionOutcome::default();
            }
            refused_for_memory(message)
        }
    }
}

fn curve_evidence_covers_request(
    curves: Option<&VideoMemoryCurveBundle>,
    contract: &MemoryProviderContract,
    request: &VideoAdmissionInputs<'_>,
) -> bool {
    let Some(curves) = curves else {
        return false;
    };
    let Some(calibration) = contract.calibration.as_ref() else {
        return false;
    };
    let (Some(transformer_variant), Some(decoder)) = (request.transformer_variant, request.decoder)
    else {
        return false;
    };
    let geometries = request.geometries();
    let curve_overlay = video_curve_overlay(request.overlay);
    curves.curves.iter().any(|curve| {
        curve.model_id == request.model_id
            && curve.model_family == request.model_family
            && curve.route == request.route
            && curve.provider == contract.provider_id
            && curve.backend == curve_backend(request.lane)
            && curve.tier == crate::mlx_fit_gate::plan_tier_key(request.tier)
            && curve.transformer_variant == transformer_variant
            && curve.decoder == decoder
            && curve.mode == request.mode
            && curve.reference_shape == request.reference_shape
            && curve.reference_count == request.reference_count
            && curve.frames_per_second.contains(&request.fps)
            && curve.overlay.as_deref() == curve_overlay.as_deref()
            && curve.calibration_abi == gen_core::MEMORY_CALIBRATION_ABI
            && curve.calibration_fingerprint == calibration.fingerprint
            && geometries.iter().all(|geometry| {
                curves
                    .evaluate(VideoCurveQuery {
                        model_id: request.model_id,
                        model_family: request.model_family,
                        route: request.route,
                        provider: &contract.provider_id,
                        backend: curve_backend(request.lane),
                        tier: crate::mlx_fit_gate::plan_tier_key(request.tier),
                        transformer_variant,
                        decoder,
                        mode: request.mode,
                        reference_shape: request.reference_shape,
                        reference_count: request.reference_count,
                        frames_per_second: request.fps,
                        overlay: curve_overlay.as_deref(),
                        rung: curve.rung,
                        load_shape: curve_load_shape(contract.load_shape),
                        calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
                        calibration_fingerprint: &calibration.fingerprint,
                        decode_pass: curve_decode_pass(geometry.decode_pass),
                        geometry: VideoCurveGeometry {
                            width: geometry.width,
                            height: geometry.height,
                            frames: geometry.estimate_frames(),
                            batch: geometry.batch,
                        },
                    })
                    .is_some()
            })
    })
}

/// Whether a ladder rejection may be suppressed as a pure **estimate-margin artifact** on a
/// **floor-shaped peak** — the only refusal `admit_video_generation`'s non-regression guard is
/// entitled to swallow.
///
/// Both conjuncts are load-bearing and neither implies the other:
///
/// 1. **`needed_gb` must not exceed the widened resident floor.** This is the scope check, and it
///    is the whole reason this function exists rather than the budget comparison alone. On a
///    fallback [`floor_phase_peaks`] candidate this holds; on a fitted affine per-phase curve it
///    may not. A guard that compared only the floor to the budget would suppress a genuine
///    all-rungs-reject on a host that fits the weights but not the fitted phase peak, return
///    [`VideoAdmissionOutcome::default()`], and run the job resident into an OOM. Comparing the
///    REJECTED peak keeps the suppression attached to the claim its name makes.
/// 2. **The unwidened resident floor must fit.** This is the non-regression condition proper: it
///    is the same weights+headroom-vs-budget comparison `mlx_fit_gate::fit_decision` already
///    applies to this load, so a job the pre-load gate admits today is never newly refused here.
///
/// No budget signal ⇒ `false`: with nothing to compare against, the ladder cannot have rejected on
/// a margin (`select_strategy` returns `Unverified`, not `Reject`), and suppressing on no evidence
/// would be the inverse of the house never-block-without-evidence posture.
fn refusal_is_a_margin_artifact(
    needed_gb: f64,
    resident_floor_bytes: u64,
    admitted_floor_bytes: u64,
    available_gb: Option<f64>,
) -> bool {
    let Some(available_gb) = available_gb else {
        return false;
    };
    // The caller produces `admitted_floor_bytes` through the SAME policy function `select_strategy`
    // graded the floor candidate with (sc-22508), so the two sides of the comparison are produced
    // by one conversion rather than two roundings.
    let widened_floor_gb = crate::memory_strategy::peak_bytes_to_gb(admitted_floor_bytes);
    let floor_gb = crate::memory_strategy::peak_bytes_to_gb(resident_floor_bytes);
    needed_gb <= widened_floor_gb && floor_gb <= available_gb
}

/// Native H3 row sizing borrows the same decoded carrier sent to generation. It is an upper
/// envelope before tokenization, not measured memory or an executed-tensor receipt.
#[derive(Clone, Copy)]
pub(crate) struct NativeQuantRequest<'a> {
    pub(crate) shape: gen_core_h3::veda::workspace::Request<'a>,
    pub(crate) evaluations: Option<u32>,
}

impl<'a> NativeQuantRequest<'a> {
    fn shape_at(
        self,
        geometry: VideoAdmissionGeometry,
    ) -> gen_core_h3::veda::workspace::Request<'a> {
        gen_core_h3::veda::workspace::Request {
            width: geometry.width,
            height: geometry.height,
            frames: geometry.estimate_frames(),
            count: geometry.batch,
            ..self.shape
        }
    }

    fn rows_at(
        self,
        native: &gen_core::h3_memory::NativeAllocationFacts,
        geometry: VideoAdmissionGeometry,
    ) -> gen_core::Result<gen_core::h3_memory::NativeRows> {
        native.request_rows(
            self.shape_at(geometry),
            self.evaluations
                .map(|n| n as usize)
                .unwrap_or(native.default_evaluations),
        )
    }
}

fn planned_stage_weights(
    contract: &MemoryProviderContract,
    lane: VideoLane,
    strategy: MemoryStrategy,
    placement: OffloadPolicy,
) -> (u64, u64) {
    if strategy != MemoryStrategy::Resident
        || contract.load_shape != gen_core::LoadShape::EagerMaterialization
        || placement != OffloadPolicy::Resident
    {
        return (0, 0);
    }
    if lane == VideoLane::Candle && contract.provider_id == "scail2_14b" {
        // The Candle provider loads TE, CLIP, DiT and VAE as one cached Components value
        // during the first generation. All four survive denoise and output conversion.
        let resident = contract.total_resident_bytes();
        return (resident, resident);
    }
    (
        contract.asset_facts.transformer_bytes,
        contract.asset_facts.decoder_bytes,
    )
}

/// The ladder subtracts the observed weight credit once from the final phase envelope.
/// Include that credit here so it can never cancel new live buffers. Without per-component
/// attribution, any weight outside the cached set could belong to this stage.
fn planned_phase_before_credit(
    live: u64,
    stage_weight: u64,
    total_weights: u64,
    credit: u64,
) -> Option<u64> {
    let uncovered = stage_weight.min(total_weights.checked_sub(credit)?);
    live.checked_add(uncovered)?.checked_add(credit)
}

#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
pub(crate) fn admit_video_host_bytes(
    needed: u64,
    available: Option<u64>,
) -> crate::WorkerResult<()> {
    if needed == 0 {
        return Ok(());
    }
    let decision = crate::admission::with_refusal_message(
        crate::admission::video::admit_video_host_ram(
            "video_output",
            "planned_video_host_output",
            needed,
            available,
        ),
        |refusal| {
            if refusal.reason_code == "budget_probe_unavailable" {
                format!(
                    "planned video output needs {needed} additional host bytes, but available host RAM could not be verified"
                )
            } else {
                format!(
                    "planned video output needs {needed} additional host bytes, only {} are available",
                    refusal.available_bytes
                )
            }
        },
    );
    match decision {
        crate::admission::AdmissionDecision::Refuse(refusal) => {
            Err(crate::admission::refusal_to_worker_error(refusal))
        }
        _ => Ok(()),
    }
}

#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
pub(crate) fn additional_physical_host_bytes(
    plan: &gen_core::VideoRenderPlan,
    domain: gen_core::MemoryBudgetDomain,
) -> gen_core::Result<u64> {
    // A live physical-RAM probe sees the request's existing RGB storage. All provider-side
    // resized inputs, including driving/mask f32 stacks, are still future allocations.
    plan.minimum_live_bytes(domain)?
        .checked_sub(plan.source_bytes(domain))
        .ok_or_else(|| {
            gen_core::Error::Unsupported(
                "video host peak is below its live input allocation".into(),
            )
        })
}

/// A weights-free projection of the provider plan. The gate grades each distinct physical
/// geometry, including its interior codec write cap. Logical output and scope identity remain
/// provider-owned even when a padded segment or a decoder chunk binds the reservation.
pub(crate) struct PlannedVideoReservation {
    pub(crate) plan: gen_core::VideoRenderPlan,
    pub(crate) overlay: Option<String>,
    geometries: Vec<VideoAdmissionGeometry>,
    decode_live_bytes: u64,
    denoise_live_bytes: u64,
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    pub(crate) additional_host_bytes: u64,
}

impl PlannedVideoReservation {
    pub(crate) fn geometries(&self) -> &[VideoAdmissionGeometry] {
        &self.geometries
    }

    pub(crate) fn new(
        plan: gen_core::VideoRenderPlan,
        model: &str,
        lane: VideoLane,
        overlay: Option<String>,
    ) -> gen_core::Result<Self> {
        use gen_core::MemoryBudgetDomain::{DeviceVram, UnifiedMemory};
        let domain = match lane {
            VideoLane::Mlx => UnifiedMemory,
            VideoLane::Candle => DeviceVram,
        };
        let layout = plan.layout();
        if layout.domain != domain {
            return Err(gen_core::Error::Unsupported(format!(
                "{model} video plan uses {:?} on the {} lane",
                layout.domain,
                lane.as_key()
            )));
        }
        let mut geometries = Vec::new();
        for phase in &layout.phases {
            let geometry = phase.identity.geometry;
            for candidate in sceneworks_core::video_request::video_admission_for_decode_pass(
                model,
                lane,
                geometry.width,
                geometry.height,
                geometry.frames,
                phase.decode_chunk_frames,
            ) {
                if !geometries.contains(&candidate) {
                    geometries.push(candidate);
                }
            }
        }
        let decode_live_bytes = plan.minimum_decode_live_bytes(domain)?;
        let denoise_live_bytes = plan.minimum_denoise_live_bytes(domain)?;
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        let additional_host_bytes =
            additional_physical_host_bytes(&plan, gen_core::MemoryBudgetDomain::HostRam)?;
        Ok(Self {
            plan,
            overlay,
            geometries,
            decode_live_bytes,
            denoise_live_bytes,
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            additional_host_bytes,
        })
    }
}

/// Both borrows refer to the same attempt. The provider projects its sealed revision from these
/// exact request bytes after the existing ladder selects a rung.
#[derive(Clone, Copy)]
pub(crate) struct PlannedVideoRequest<'a> {
    pub(crate) reservation: &'a PlannedVideoReservation,
    pub(crate) request: &'a gen_core::GenerationRequest,
    pub(crate) provider_tier: Option<MemoryNumericTier>,
}

/// Everything `admit_video_generation` needs that is not on the generator.
pub(crate) struct VideoAdmissionInputs<'a> {
    pub(crate) planned: Option<PlannedVideoRequest<'a>>,
    pub(crate) native_quant_request: Option<NativeQuantRequest<'a>>,
    /// Provider-priced incremental H3 workspace in this lane's GPU or unified memory pool.
    pub(crate) continuity_bytes: u64,
    pub(crate) model_id: &'a str,
    /// The resolved catalog family, not the engine descriptor family.
    pub(crate) model_family: &'a str,
    /// The resolved engine id.
    pub(crate) route: &'a str,
    /// Evidence-mode key (`text_to_video`, `image_to_video`, or another explicitly measured mode).
    pub(crate) mode: &'a str,
    pub(crate) reference_count: u32,
    /// Exact carrier used by the references. Must be `none` iff `reference_count` is zero.
    pub(crate) reference_shape: &'a str,
    pub(crate) overlay: Option<&'a str>,
    pub(crate) lane: VideoLane,
    pub(crate) tier: MemoryNumericTier,
    pub(crate) transformer_variant: Option<Ltx25TransformerVariant>,
    pub(crate) decoder: Option<Ltx25Decoder>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) frames: u32,
    /// Provider-resolved VAE temporal chunk. `None` means one invocation sees the whole clip; zero
    /// is normalized by core to the providers' minimum of one.
    pub(crate) decode_chunk_size: Option<u32>,
    /// Output FPS is part of the measured surface even though the affine curve is frame-count
    /// keyed. SC-18810 exercised 24 and 30 fps; values outside that envelope fail open.
    pub(crate) fps: u32,
    pub(crate) runtime: Option<VideoRuntimeMemoryState>,
    pub(crate) headroom_bytes: u64,
    /// Recorded LoRA/overlay bytes added to the resolved video minimum (`E2`), aligned with
    /// pre-guard `VideoMinimumProvider`.
    pub(crate) overlay_bytes: u64,
    /// Optional catalog manifest entry for external Wan checkpoint fallback (`E2`), aligned with
    /// pre-guard `VideoMinimumProvider`.
    pub(crate) manifest_entry: Option<&'a sceneworks_core::contracts::JsonObject>,
    /// Whether the request carries an exact-replay memory strategy pin (`E5`). Replay-pinned
    /// requests keep today's refusal and composition behavior.
    pub(crate) exact_replay_pinned: bool,
    /// What the request's active NAG adds above the NAG-off evidence, as the loaded provider prices
    /// it (`Generator::request_nag_workspace_bytes`, SW-7523); `0` without active NAG. Every anchor,
    /// curve and contract figure is NAG-off: the resolved minimum adds this once here, and the
    /// caller folds it into `headroom_bytes` once for the ladder.
    pub(crate) nag_workspace_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct VideoRuntimeMemoryState {
    pub(crate) budget: MemoryBudget,
    pub(crate) cache_state: MemoryCacheState,
    pub(crate) load_policy: OffloadPolicy,
    /// Fixed backend-committed delta captured around this generator's cold load. This is not
    /// recomputed from a historical external baseline on warm requests.
    pub(crate) provider_resident_bytes: u64,
}

impl VideoAdmissionInputs<'_> {
    fn allows_minimum_fallback(&self) -> bool {
        self.continuity_bytes == 0 && !self.exact_replay_pinned
    }

    fn geometries(&self) -> std::borrow::Cow<'_, [VideoAdmissionGeometry]> {
        match self.planned {
            Some(planned) => std::borrow::Cow::Borrowed(planned.reservation.geometries()),
            None => {
                std::borrow::Cow::Owned(sceneworks_core::video_request::video_admission_geometries(
                    self.model_id,
                    self.lane,
                    self.width,
                    self.height,
                    self.frames,
                    self.decode_chunk_size,
                ))
            }
        }
    }

    fn scope_geometry(&self) -> MemoryGeometry {
        self.planned.map_or_else(
            || MemoryGeometry {
                width: self.width,
                height: self.height,
                batch: 1,
                frames: self.frames,
                reference_count: self.reference_count,
            },
            |planned| planned.reservation.plan.geometry(),
        )
    }
}

impl VideoRuntimeMemoryState {
    fn selector_budget(self) -> Option<Budget> {
        const BYTES_PER_GIB: f64 = crate::fit_gate::BYTES_PER_GIB;
        Some(Budget {
            available_gb: self
                .budget
                .total_bytes
                .saturating_sub(self.budget.committed_bytes) as f64
                / BYTES_PER_GIB,
            reclaimable_gb: self.budget.reclaimable_bytes as f64 / BYTES_PER_GIB,
            total_gb: self.budget.total_bytes as f64 / BYTES_PER_GIB,
            reserved_headroom_gb: self.budget.reserved_headroom_bytes as f64 / BYTES_PER_GIB,
        })
    }
}

/// Capture the live runtime memory budget snapshot via `admission::budget` for video admission.
///
/// The generator-cache callback supplies the fixed cold-load provider delta and cache state
/// separately, so admission can credit only this provider's already-resident bytes while leaving
/// unrelated live allocations charged.
pub(crate) fn live_video_runtime_state(
    engine_id: &str,
    cache_state: MemoryCacheState,
    load_policy: OffloadPolicy,
    provider_resident_bytes: u64,
    retained_weight_bytes: Option<u64>,
) -> crate::WorkerResult<Option<VideoRuntimeMemoryState>> {
    Ok(crate::admission::budget::probe_video_runtime_memory_budget(
        engine_id,
        cache_state,
        provider_resident_bytes,
        retained_weight_bytes,
    )?
    .map(|budget| VideoRuntimeMemoryState {
        budget,
        cache_state,
        load_policy,
        provider_resident_bytes,
    }))
}

#[cfg(test)]
fn candle_budget_from_total_free(
    raw_total_bytes: u64,
    raw_free_bytes: u64,
    cap_bytes: Option<u64>,
    retained_bytes: Option<u64>,
    provider_resident_bytes: u64,
) -> Option<MemoryBudget> {
    let reserve_bytes = crate::admission::budget::gib_to_bytes_ceil(
        crate::fit_gate::DEDICATED_VRAM_ALLOCATOR_SLACK_GB,
    );
    crate::admission::budget::candle_driver_snapshot_from_total_free(
        raw_total_bytes,
        raw_free_bytes,
        cap_bytes,
        retained_bytes,
        provider_resident_bytes,
        reserve_bytes,
        MemoryCacheState::Cold,
    )
    .ok()?
    .domain(sceneworks_core::admission::BudgetDomain::DeviceVram)
    .map(|domain| domain.to_gen_core_budget())
}

/// Which lane this build's video path executes on.
#[cfg(target_os = "macos")]
pub(crate) const LANE: VideoLane = VideoLane::Mlx;
#[cfg(not(target_os = "macos"))]
pub(crate) const LANE: VideoLane = VideoLane::Candle;

/// Bridge the gen-core strategy back to the rung spelling `sceneworks-core` returns. The inverse of
/// `memory_strategy::strategy_from_rung`, and exhaustive for the same reason.
const fn rung_of(strategy: MemoryStrategy) -> StrategyRung {
    match strategy {
        MemoryStrategy::Resident => StrategyRung::Resident,
        MemoryStrategy::StagedResidency => StrategyRung::StagedResidency,
        MemoryStrategy::BoundedDecode => StrategyRung::BoundedDecode,
        MemoryStrategy::BoundedAttention => StrategyRung::BoundedAttention,
        MemoryStrategy::BoundedTransformerResidency => StrategyRung::BoundedTransformerResidency,
    }
}

/// Admit one video request, sparse or dense (sc-25777). A Veda sparse request runs the SAME dense
/// ladder selection a dense request does — so it receives the memory strategy and run context
/// dense admission would choose — graded with the complete sparse workspace bound charged on top
/// of the activation headroom, so the selected rung must fit dense peak plus sparse bytes. The
/// native floor at the selected composition plus that bound is then checked against the same
/// snapshot, which still refuses when no packaged evidence routes the request.
pub(crate) fn admit_video_generation_with_veda(
    generator: &dyn gen_core::Generator,
    request: VideoAdmissionInputs<'_>,
    sparse: Option<&gen_core_h3::veda::workspace::WorkspaceBound>,
    floor_headroom_bytes: u64,
) -> crate::WorkerResult<VideoAdmissionOutcome> {
    let continuity_bytes = request.continuity_bytes;
    let lane = request.lane;
    let outcome = admit_with_veda_bound(
        generator,
        request,
        sparse,
        floor_headroom_bytes.saturating_add(continuity_bytes),
        admit_video_generation,
    )?;
    if continuity_bytes != 0 && outcome.refusal.is_none() && outcome.context.is_none() {
        let domain = match lane {
            VideoLane::Mlx => crate::admission::BudgetDomain::UnifiedMemory,
            VideoLane::Candle => crate::admission::BudgetDomain::DeviceVram,
        };
        let message = "Could not verify a memory strategy for the linked MiniMax-H3 render.";
        return Err(crate::admission::refusal_to_worker_error(
            crate::admission::AdmissionRefusal::probe_unavailable(
                "minimax_h3",
                crate::admission::AdmissionPhase::Run,
                domain,
                Vec::new(),
                Vec::new(),
                message,
            )
            .with_message(message),
        ));
    }
    Ok(outcome)
}

fn veda_device_workspace_bytes(bound: &gen_core_h3::veda::workspace::WorkspaceBound) -> u64 {
    match bound.backend {
        gen_core_h3::veda::workspace::Backend::Cuda => bound.device_peak_bytes(),
        gen_core_h3::veda::workspace::Backend::Mlx => bound.unified_peak_bytes(),
    }
}

fn admit_with_veda_bound(
    generator: &dyn gen_core::Generator,
    mut request: VideoAdmissionInputs<'_>,
    sparse: Option<&gen_core_h3::veda::workspace::WorkspaceBound>,
    floor_headroom_bytes: u64,
    dense: impl FnOnce(&dyn gen_core::Generator, VideoAdmissionInputs<'_>) -> VideoAdmissionOutcome,
) -> crate::WorkerResult<VideoAdmissionOutcome> {
    let native_cuda = request.lane == VideoLane::Candle
        && generator
            .memory_strategy_contract()
            .and_then(|contract| contract.phase_facts.as_ref())
            .and_then(|facts| facts.native_quant.as_ref())
            .is_some();
    if native_cuda {
        // The shared selector composes Veda with the selected DiT attention lifetime. Adding its
        // scalar to all phases, or applying a resident-weight gate afterward, contradicts that plan.
        let outcome = dense(generator, request);
        if outcome.refusal.is_none() && outcome.context.is_none() {
            let decision = crate::admission::with_refusal_message(
                crate::admission::video::admit_video_run_decision(
                    crate::admission::AdmissionRouteFamily::VideoFailClosed,
                    "minimax_h3",
                    "candle",
                    "native_cuda",
                    crate::admission::BudgetDomain::DeviceVram,
                    None,
                    None,
                    crate::admission::EvidenceBasis::Unpriced,
                    MemoryStrategy::Resident,
                ),
                |_| {
                    "H3 CUDA admission could not establish a supported device-memory strategy for this request; no tensors were loaded. Check the available GPU memory and the source's supported offload/window configurations.".to_owned()
                },
            );
            let refusal = decision
                .refusal()
                .cloned()
                .expect("VideoFailClosed must refuse unpriced H3 CUDA strategy");
            return Err(crate::admission::refusal_to_worker_error(refusal));
        }
        return Ok(outcome);
    }
    let Some(bound) = sparse else {
        return Ok(dense(generator, request));
    };
    let runtime = request.runtime;
    request.headroom_bytes = request
        .headroom_bytes
        .checked_add(veda_device_workspace_bytes(bound))
        .ok_or_else(|| crate::WorkerError::InvalidPayload("Veda admission size overflow".into()))?;
    let outcome = dense(generator, request);
    if outcome.refusal.is_some() {
        return Ok(outcome);
    }
    admit_veda_workspace(
        generator.memory_strategy_contract(),
        bound,
        outcome.context.as_ref().map(|context| &context.selection),
        runtime,
        floor_headroom_bytes,
    )?;
    Ok(outcome)
}

/// Sparse admission never treats a dense-only curve as a measured sparse outcome. Retain the
/// conservative native dense floor at the selected composition and add the complete
/// request/predictor/fallback bound. The same-moment budget is consulted after computing the
/// problem bound, never to enlarge it.
pub(crate) fn admit_veda_workspace(
    contract: Option<&MemoryProviderContract>,
    bound: &gen_core_h3::veda::workspace::WorkspaceBound,
    selection: Option<&gen_core::MemorySelection>,
    runtime: Option<VideoRuntimeMemoryState>,
    headroom_bytes: u64,
) -> crate::WorkerResult<()> {
    let contract = contract.ok_or_else(|| {
        crate::WorkerError::InvalidPayload(
            "Veda admission requires the native H3 memory contract".into(),
        )
    })?;
    let (backend, domain) = match bound.backend {
        gen_core_h3::veda::workspace::Backend::Cuda => {
            ("candle", crate::admission::BudgetDomain::DeviceVram)
        }
        gen_core_h3::veda::workspace::Backend::Mlx => {
            ("mlx", crate::admission::BudgetDomain::UnifiedMemory)
        }
    };
    let available = runtime.map(|rt| {
        rt.budget
            .total_bytes
            .saturating_sub(rt.budget.committed_bytes)
    });
    let need = if let Some(rt) = runtime {
        // H3 releases conditioning, DiT and VAE phases on both native backends even at
        // default settings. Preserve that structural staging in the dense baseline, composed with
        // whatever rung dense admission selected.
        let mut engaged = selection
            .map(|selection| contract.engaged_composition_for_selection(selection))
            .unwrap_or_default();
        if !engaged.contains(&MemoryStrategy::StagedResidency) {
            engaged.push(MemoryStrategy::StagedResidency);
        }
        let base = crate::mlx_fit_gate::estimate_floor_weights_bytes(contract, &engaged);
        let credit = rt
            .provider_resident_bytes
            .min(rt.budget.committed_bytes)
            .min(base);
        base.checked_sub(credit)
            .and_then(|n| n.checked_add(headroom_bytes))
            .and_then(|n| n.checked_add(veda_device_workspace_bytes(bound)))
            .ok_or_else(|| {
                crate::WorkerError::InvalidPayload("Veda admission size overflow".into())
            })?
    } else {
        veda_device_workspace_bytes(bound)
    };
    let decision = crate::admission::with_refusal_message(
        crate::admission::video::admit_veda_workspace_bytes(
            backend,
            domain,
            "minimax_h3",
            need,
            available,
        ),
        |refusal| {
            if refusal.reason_code == "budget_probe_unavailable" {
                "Veda admission could not read the live device/unified memory budget".to_owned()
            } else {
                format!(
                    "Veda {:?} plan {} needs {} bytes (dense native floor plus complete sparse/fallback workspace {}), but {} bytes are available",
                    bound.backend,
                    bound.plan,
                    need,
                    veda_device_workspace_bytes(bound),
                    refusal.available_bytes
                )
            }
        },
    );
    match decision {
        crate::admission::AdmissionDecision::Refuse(refusal) => {
            Err(crate::admission::refusal_to_worker_error(refusal))
        }
        _ => Ok(()),
    }
}

/// Archived catalog baseline arithmetic, retained only to keep historical measurement fixtures
/// meaningful. Production CUDA H3 composes source-derived per-phase allocation facts.
#[cfg(test)]
pub(crate) fn veda_cold_peak_gb(
    dense_baseline_gb: f64,
    sparse: Option<&gen_core_h3::veda::workspace::WorkspaceBound>,
) -> f64 {
    sparse.map_or(dense_baseline_gb, |bound| {
        dense_baseline_gb + veda_device_workspace_bytes(bound) as f64 / (1024. * 1024. * 1024.)
    })
}

/// Historical Veda-only host fixture. Production H3 checks the provider's complete source
/// preparation, retained host weights, media and Veda host bound together.
#[cfg(test)]
fn veda_host_workspace_bytes(bound: &gen_core_h3::veda::workspace::WorkspaceBound) -> u64 {
    bound.host_peak_bytes()
}

#[cfg(test)]
fn admit_veda_host_workspace(
    bound: &gen_core_h3::veda::workspace::WorkspaceBound,
    available: Option<u64>,
) -> crate::WorkerResult<()> {
    let needed = veda_host_workspace_bytes(bound);
    admit_h3_host_bytes(needed, available)
}

#[cfg(any(native_lane, test))]
pub(crate) fn admit_h3_host_bytes(needed: u64, available: Option<u64>) -> crate::WorkerResult<()> {
    let decision = crate::admission::with_refusal_message(
        crate::admission::video::admit_video_host_ram(
            "minimax_h3",
            "h3_host_workspace",
            needed,
            available,
        ),
        |refusal| {
            if refusal.reason_code == "budget_probe_unavailable" {
                "H3 host-memory admission could not read available RAM; refusing tensor/predictor preparation".to_owned()
            } else {
                format!(
                    "H3 host preparation/retained workspace needs {needed} bytes, but host RAM has {} bytes available. Free host RAM or use a machine with more RAM; a larger GPU does not resolve this pool limit.",
                    refusal.available_bytes
                )
            }
        },
    );
    match decision {
        crate::admission::AdmissionDecision::Refuse(refusal) => {
            Err(crate::admission::refusal_to_worker_error(refusal))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests;
