//! Measured memory anchors and the two-anchor peak derivation built on them (`SW-7418` / `MMA-2`,
//! superseding the single-anchor rule of sc-22507 / epic 22505).
//!
//! # The two-anchor rule
//!
//! Memory evidence is **two measured anchors per model quant** (`(model, quant tier, backend lane,
//! transformer variant, decoder)`):
//!
//! * **Resident anchor** ([`AnchorRole::Resident`]) — measured per-phase peaks with no memory
//!   optimization engaged (or the staged composition for an engine that unconditionally stages
//!   every request, e.g. MLX `minimax_h3_image`).
//! * **Optimized anchor** ([`AnchorRole::Optimized`]) — measured per-phase peaks with every
//!   equivalent memory measure the engine implements for that model quant engaged at once. Where
//!   the engine implements no equivalent measure, one capture serves as both anchors
//!   ([`AnchorRole::ResidentAndOptimized`]).
//!
//! Every partly optimized composition between the two anchors is **derived** from both anchors
//! ([`ModelQuantAnchors::derive_between_anchors`]): starting from the resident anchor, each
//! bounded measure the composition engages takes its measured share from the optimized anchor in
//! place of a single-anchor architecture bound, so derived peaks lie between the two anchors at
//! the same geometry.
//!
//! Every request geometry and every job mode of a model quant is **derived**, never measured on a
//! grid:
//!
//! * **Request geometry** scales from the model quant's optimized anchor
//!   ([`MemoryAnchor::scale_optimized_image_peak`], [`MemoryAnchor::scale_optimized_video_peak`]):
//!   bounded terms (transformer window, decode tile, attention chunk) stay fixed at the anchor's
//!   measured level, while geometry-dependent terms (latents, conditioning tokens, references,
//!   decode output buffers) scale to the requested canvas/frames/batch.
//! * **Job mode** is derived from the model quant's anchors rather than refused across mode: extra
//!   conditioning (edit references, start frames) scales as geometry, and mode-only components
//!   add their recorded [`MemoryAnchor::mode_component_bytes`] plus activations from
//!   [`MemoryAnchor::architecture_facts`], stamped `anchor_derived`.
//! * **Interim minimums (D5)** — before the measurement campaign completes a model quant's
//!   optimized anchor, a derivable resident or Candle lane-default staged anchor
//!   ([`AnchorRole::Interim`]) derives the optimized composition from the row's own recorded
//!   [`MemoryAnchor::component_bytes`] and [`MemoryAnchor::architecture_facts`], with zero model
//!   files read at runtime.
//!
//! # Store integrity and runtime trust (E7)
//!
//! The store is checked in at `config/memory-anchors.json` and validated against the immutable
//! retained evidence it cites (`PACKAGED_MEMORY_ANCHOR_SOURCES`): every anchor's source file must
//! hash to the recorded digest and its phase peaks must match the source record byte-for-byte.
//! Every image and video anchor row carries its own `modelQuantId`, `anchorRole`,
//! `componentBytes` (including `modeComponentBytes` for mode-only components), and
//! `architectureFacts`, so admission never touches model files on disk.
//!
//! Runtime lookups NEVER consult loader-closure digests, currency, `is_current`, or stale reasons
//! (E7): a pin bump changes no minimum. Staleness is advisory tooling provenance for capture
//! campaigns only.
//!
//! Like `video_memory_curves`, this module deliberately has no `gen-core` dependency; worker lanes
//! translate their own backend/rung/load-shape types at the edge.
//!
//! # Catalog coverage and validated domain
//!
//! The store spans the WHOLE routing catalog, image and video, both backend lanes, and every
//! catalog cell is classified either by a measured [`MemoryAnchor`] or an explicit
//! [`AnalyticOnlyEntry`]. An anchor's model-quant identity is `(model, tier, backend lane,
//! transformer variant, decoder)`: a request on a different transformer variant or decoder is a
//! different model quant and is not derivable without an explicit component-delta row.
//!
//! Legacy single-anchor laws ([`MemoryAnchor::derive_phase_peaks`],
//! [`MemoryAnchor::derive_video_phase_peaks`], [`MemoryAnchor::derive_image_phase_peaks`],
//! [`MemoryAnchor::derive_mlx_image_phase_peaks`]) remain available for D5 interim derivation and
//! existing lane callers; their regime guards still prevent an unbounded request from being priced
//! from a bounded single anchor.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub mod ideogram46;

use crate::memory_calibration::{AnchorRegime, Ltx25Decoder, Ltx25TransformerVariant};

#[path = "sdxl_cuda_memory_endpoints.rs"]
pub mod sdxl_cuda_memory_endpoints;

mod clip_encoding;
pub use clip_encoding::{estimate_ltx25_clip_encoding, ClipEncodingMemoryEstimate};

pub const MEMORY_ANCHOR_SCHEMA_VERSION: u32 = 1;

/// The checked-in anchor store.
pub const PACKAGED_MEMORY_ANCHORS: &str = include_str!("../../../config/memory-anchors.json");

/// Immutable retained evidence the anchors were extracted from. Every anchor's `source.path` must
/// name one of these files, whose bytes are compiled in so the handshake cannot be bypassed by
/// editing the file on disk.
///
/// EVERY retained corpus is packaged (sc-22666, epic 22657 E5). Packaging used to be a per-model
/// opt-in because the candle image lane priced a cell with per-pixel slopes fitted on Krea Turbo,
/// so anchoring another model from a freshly committed corpus would have repriced it with borrowed
/// slopes. Since sc-22663 the image lanes fit nothing — the law decomposes each anchor's OWN
/// measured peaks against the contract's component bytes — so there is no slope left to borrow and
/// a retained corpus that is not compiled in is a defect rather than a deferral.
/// `scripts/extract-memory-anchors.mjs` fails when it walks a corpus that could anchor a catalog
/// cell but is absent from this list, so the packaging can never silently lapse again.
///
/// Keep sorted by path; `include_str!` paths are relative to this crate's `src/`.
const PACKAGED_MEMORY_ANCHOR_SOURCES: &[(&str, &str)] = &[
    (
        "docs/calibration/sc-15859/z-image-turbo-bf16-candle-anchor.json",
        include_str!("../../../docs/calibration/sc-15859/z-image-turbo-bf16-candle-anchor.json"),
    ),
    (
        "docs/calibration/sc-15859/z-image-turbo-q4-candle-anchor.json",
        include_str!("../../../docs/calibration/sc-15859/z-image-turbo-q4-candle-anchor.json"),
    ),
    (
        "docs/calibration/sc-15859/z-image-turbo-q8-candle-anchor.json",
        include_str!("../../../docs/calibration/sc-15859/z-image-turbo-q8-candle-anchor.json"),
    ),
    (
        "docs/calibration/sc-18791/ltx25-mlx-evidence.seed.json",
        include_str!("../../../docs/calibration/sc-18791/ltx25-mlx-evidence.seed.json"),
    ),
    (
        "docs/calibration/sc-22738/flux-dev-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux-dev-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux-dev-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux-dev-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux-dev-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux-dev-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux-dev-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux-dev-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux-dev-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux-dev-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux-dev-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux-dev-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux-schnell-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux-schnell-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux-schnell-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux-schnell-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux-schnell-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux-schnell-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux-schnell-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux-schnell-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux-schnell-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux-schnell-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux-schnell-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux-schnell-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-dev-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-dev-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-dev-bf16-mlx-exceeded-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-dev-bf16-mlx-exceeded-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-dev-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-dev-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-dev-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-dev-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-dev-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-dev-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-dev-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-dev-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-klein-9b-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-klein-9b-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-klein-9b-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-klein-9b-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-klein-9b-kv-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-klein-9b-kv-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-klein-9b-kv-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-klein-9b-kv-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-klein-9b-kv-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-klein-9b-kv-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-klein-9b-kv-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-klein-9b-kv-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-klein-9b-kv-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-klein-9b-kv-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-klein-9b-kv-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-klein-9b-kv-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-klein-9b-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-klein-9b-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-klein-9b-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-klein-9b-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-klein-9b-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-klein-9b-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/flux2-klein-9b-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/flux2-klein-9b-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ideogram-4-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ideogram-4-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ideogram-4-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ideogram-4-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ideogram-4-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ideogram-4-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ideogram-4-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ideogram-4-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ideogram-4-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ideogram-4-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ideogram-4-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ideogram-4-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ideogram-4-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ideogram-4-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ideogram-4-turbo-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ideogram-4-turbo-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ideogram-4-turbo-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ideogram-4-turbo-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ideogram-4-turbo-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ideogram-4-turbo-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ideogram-4-turbo-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ideogram-4-turbo-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ideogram-4-turbo-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ideogram-4-turbo-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/illustrious-xl-v1-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/illustrious-xl-v1-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/illustrious-xl-v1-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/illustrious-xl-v1-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/illustrious-xl-v1-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/illustrious-xl-v1-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/illustrious-xl-v2-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/illustrious-xl-v2-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/illustrious-xl-v2-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/illustrious-xl-v2-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/illustrious-xl-v2-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/illustrious-xl-v2-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/instantid-realvisxl-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/instantid-realvisxl-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/kolors-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/kolors-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/kolors-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/kolors-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/kolors-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/kolors-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/krea-2-raw-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/krea-2-raw-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/krea-2-raw-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/krea-2-raw-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/krea-2-raw-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/krea-2-raw-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/krea-2-raw-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/krea-2-raw-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/krea-2-raw-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/krea-2-raw-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/krea-2-raw-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/krea-2-raw-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/krea-2-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/krea-2-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/krea-2-turbo-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/krea-2-turbo-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/krea-2-turbo-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/krea-2-turbo-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/krea-2-turbo-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/krea-2-turbo-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/krea-2-turbo-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/krea-2-turbo-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ltx-2-3-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ltx-2-3-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ltx-2-3-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ltx-2-3-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ltx-2-3-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ltx-2-3-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ltx-2-3-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ltx-2-3-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ltx-2-3-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ltx-2-3-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ltx-2-5-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ltx-2-5-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ltx-2-5-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ltx-2-5-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ltx-2-5-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ltx-2-5-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ltx-2-5-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ltx-2-5-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ltx-2-5-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ltx-2-5-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/ltx-2-5-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/ltx-2-5-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/mage-flow-edit-base-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/mage-flow-edit-base-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/mage-flow-edit-base-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/mage-flow-edit-base-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/mage-flow-edit-base-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/mage-flow-edit-base-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/mage-flow-edit-base-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/mage-flow-edit-base-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/mage-flow-edit-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/mage-flow-edit-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/mage-flow-edit-turbo-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/mage-flow-edit-turbo-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/mage-flow-edit-turbo-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/mage-flow-edit-turbo-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/mage-flow-edit-turbo-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/mage-flow-edit-turbo-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/mage-flow-edit-turbo-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/mage-flow-edit-turbo-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/mage-flow-edit-turbo-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/mage-flow-edit-turbo-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/mage-flow-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/mage-flow-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/minimax-h3-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/minimax-h3-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/minimax-h3-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/minimax-h3-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/minimax-h3-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/minimax-h3-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/minimax-h3-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/minimax-h3-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/minimax-h3-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/minimax-h3-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/minimax-h3-ref-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/minimax-h3-ref-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/minimax-h3-ref-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/minimax-h3-ref-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/minimax-h3-ref-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/minimax-h3-ref-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/minimax-h3-ref-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/minimax-h3-ref-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/minimax-h3-ref-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/minimax-h3-ref-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/pulid-flux-dev-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/pulid-flux-dev-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/pulid-flux-dev-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/pulid-flux-dev-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/pulid-flux-dev-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/pulid-flux-dev-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-edit-2511-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-edit-2511-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-edit-2511-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-edit-2511-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-edit-2511-lightning-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-edit-2511-lightning-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-edit-2511-lightning-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-edit-2511-lightning-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-edit-2511-lightning-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-edit-2511-lightning-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-edit-2511-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-edit-2511-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-edit-2511-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-edit-2511-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-edit-2511-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-edit-2511-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-edit-2511-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-edit-2511-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/qwen-image-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/qwen-image-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/realvisxl-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/realvisxl-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/realvisxl-lightning-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/realvisxl-lightning-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/realvisxl-lightning-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/realvisxl-lightning-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/realvisxl-lightning-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/realvisxl-lightning-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/realvisxl-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/realvisxl-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/realvisxl-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/realvisxl-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sana-1600m-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sana-1600m-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sana-1600m-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sana-1600m-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sana-1600m-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sana-1600m-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sana-1600m-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sana-1600m-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sana-sprint-1600m-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sana-sprint-1600m-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sana-sprint-1600m-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sana-sprint-1600m-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sana-sprint-1600m-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sana-sprint-1600m-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sana-sprint-1600m-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sana-sprint-1600m-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/scail2-14b-bf16-mlx-exceeded-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/scail2-14b-bf16-mlx-exceeded-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/scail2-14b-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/scail2-14b-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/scail2-14b-q4-mlx-exceeded-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/scail2-14b-q4-mlx-exceeded-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/scail2-14b-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/scail2-14b-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/scail2-14b-q8-mlx-exceeded-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/scail2-14b-q8-mlx-exceeded-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-large-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-large-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-large-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-large-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-large-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-large-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-large-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-large-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-large-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-large-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-large-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-large-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-large-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-large-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-large-turbo-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-large-turbo-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-large-turbo-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-large-turbo-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-large-turbo-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-large-turbo-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-large-turbo-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-large-turbo-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-large-turbo-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-large-turbo-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-medium-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-medium-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-medium-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-medium-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-medium-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-medium-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-medium-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-medium-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-medium-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-medium-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sd3-5-medium-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sd3-5-medium-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sdxl-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sdxl-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sdxl-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sdxl-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sdxl-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sdxl-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-fast-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-fast-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-fast-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-fast-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-fast-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-fast-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-fast-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-fast-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-fast-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-fast-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-fast-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-fast-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/sensenova-u1-8b-infographic-v3-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/wan-2-2-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/wan-2-2-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/wan-2-2-bf16-mlx-exceeded-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/wan-2-2-bf16-mlx-exceeded-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/wan-2-2-i2v-14b-bf16-mlx-exceeded-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/wan-2-2-i2v-14b-bf16-mlx-exceeded-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/wan-2-2-i2v-14b-q4-mlx-exceeded-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/wan-2-2-i2v-14b-q4-mlx-exceeded-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/wan-2-2-i2v-14b-q8-mlx-exceeded-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/wan-2-2-i2v-14b-q8-mlx-exceeded-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/wan-2-2-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/wan-2-2-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/wan-2-2-q4-mlx-exceeded-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/wan-2-2-q4-mlx-exceeded-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/wan-2-2-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/wan-2-2-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/wan-2-2-q8-mlx-exceeded-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/wan-2-2-q8-mlx-exceeded-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/wan-2-2-t2v-14b-bf16-mlx-exceeded-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/wan-2-2-t2v-14b-bf16-mlx-exceeded-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-edit-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-edit-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-edit-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-edit-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-edit-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-edit-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-edit-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-edit-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-edit-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-edit-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-edit-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-edit-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-turbo-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-turbo-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-22738/z-image-turbo-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-22738/z-image-turbo-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-24114/qwen-image-2-1-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-24114/qwen-image-2-1-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-24114/qwen-image-2-1-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-24114/qwen-image-2-1-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-24114/qwen-image-2-1-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-24114/qwen-image-2-1-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-24217/supra2-img-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-24217/supra2-img-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-24217/supra2-img-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-24217/supra2-img-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-25690/iris-3b-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-25690/iris-3b-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-25690/iris-3b-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-25690/iris-3b-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-25690/iris-3b-depth-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-25690/iris-3b-depth-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-25690/iris-3b-depth-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-25690/iris-3b-depth-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-25690/iris-3b-restore-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-25690/iris-3b-restore-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-25690/iris-3b-restore-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-25690/iris-3b-restore-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-25909/qwen-image-2-1-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-25909/qwen-image-2-1-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-25909/qwen-image-2-1-turbo-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-25909/qwen-image-2-1-turbo-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-25909/qwen-image-2-1-turbo-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-25909/qwen-image-2-1-turbo-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-25909/qwen-image-2-1-turbo-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-25909/qwen-image-2-1-turbo-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sc-25909/qwen-image-2-1-turbo-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sc-25909/qwen-image-2-1-turbo-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sc-25909/qwen-image-2-1-turbo-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sc-25909/qwen-image-2-1-turbo-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-bf16-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7490/ideogram-4-6-dev-bf16-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7490/ideogram-4-6-dev-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7490/ideogram-4-6-dev-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7490/ideogram-4-6-dev-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-fp8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-7490/ideogram-4-6-dev-fp8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-fp8-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7490/ideogram-4-6-dev-fp8-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-int8-convrot-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7490/ideogram-4-6-dev-int8-convrot-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-int8-convrot-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7490/ideogram-4-6-dev-int8-convrot-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-nf4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-7490/ideogram-4-6-dev-nf4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-nf4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7490/ideogram-4-6-dev-nf4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-7490/ideogram-4-6-dev-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-q4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7490/ideogram-4-6-dev-q4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7490/ideogram-4-6-dev-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7490/ideogram-4-6-dev-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-7490/ideogram-4-6-dev-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-q8-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7490/ideogram-4-6-dev-q8-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7490/ideogram-4-6-dev-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7490/ideogram-4-6-dev-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7490/ideogram-4-6-dev-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/anima-base-default-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/anima-base-default-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/anima-base-default-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/anima-base-default-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-base-bf16-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-base-bf16-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-base-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-base-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-base-fp8r-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-base-fp8r-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-base-fp8r-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-base-fp8r-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-base-nvfp4-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-base-nvfp4-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-base-nvfp4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-base-nvfp4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-base-q4-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-base-q4-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-base-q4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-base-q4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-base-q8-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-base-q8-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-base-q8-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-base-q8-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-bf16-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-bf16-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-fp8r-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-fp8r-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-fp8r-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-fp8r-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-nvfp4-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-nvfp4-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-nvfp4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-nvfp4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-q4-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-q4-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-q4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-q4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-q8-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-q8-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/flux3-klein-q8-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/flux3-klein-q8-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/instantid-realvisxl-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/instantid-realvisxl-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/instantid-realvisxl-bf16-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/instantid-realvisxl-bf16-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/iris-3b-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-candle/iris-3b-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-candle/iris-3b-depth-bf16-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/iris-3b-depth-bf16-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/iris-3b-depth-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/iris-3b-depth-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/iris-3b-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-candle/iris-3b-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-candle/iris-3b-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-candle/iris-3b-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-candle/iris-3b-restore-bf16-candle-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/iris-3b-restore-bf16-candle-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/iris-3b-restore-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/iris-3b-restore-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/kolors-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/kolors-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/kolors-q4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/kolors-q4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/kolors-q8-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/kolors-q8-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/ltx-2-3-q4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/ltx-2-3-q4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/ltx-2-3-q8-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/ltx-2-3-q8-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/minimax-h3-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/minimax-h3-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/moss-image-base-default-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/moss-image-base-default-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/sana-1600m-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/sana-1600m-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/sana-sprint-1600m-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/sana-sprint-1600m-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/sd3-5-large-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/sd3-5-large-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/sd3-5-large-q4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/sd3-5-large-q4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/sd3-5-large-q8-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/sd3-5-large-q8-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/sd3-5-medium-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/sd3-5-medium-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/sd3-5-medium-q4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/sd3-5-medium-q4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/sd3-5-medium-q8-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/sd3-5-medium-q8-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/sensenova-u1-8b-infographic-v3-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/sensenova-u1-8b-infographic-v3-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/sensenova-u1-8b-infographic-v3-q4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/sensenova-u1-8b-infographic-v3-q4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/sensenova-u1-8b-infographic-v3-q8-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/sensenova-u1-8b-infographic-v3-q8-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-candle/supra2-img-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-candle/supra2-img-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-iris-3b-candle/iris-3b-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-iris-3b-candle/iris-3b-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-iris-3b-candle/iris-3b-q4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-iris-3b-candle/iris-3b-q4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-iris-3b-candle/iris-3b-q8-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-iris-3b-candle/iris-3b-q8-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-iris-3b-mlx/iris-3b-q4-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-iris-3b-mlx/iris-3b-q4-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-iris-3b-mlx/iris-3b-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-iris-3b-mlx/iris-3b-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-iris-3b-mlx/iris-3b-q8-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-iris-3b-mlx/iris-3b-q8-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-iris-3b-mlx/iris-3b-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-iris-3b-mlx/iris-3b-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-krea-2-raw-candle/krea-2-raw-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-krea-2-raw-candle/krea-2-raw-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-krea-2-raw-candle/krea-2-raw-q4-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-krea-2-raw-candle/krea-2-raw-q4-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-krea-2-raw-candle/krea-2-raw-q8-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-krea-2-raw-candle/krea-2-raw-q8-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-3-mlx/ltx-2-3-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-3-mlx/ltx-2-3-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-3-mlx/ltx-2-3-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-3-mlx/ltx-2-3-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-3-mlx/ltx-2-3-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-3-mlx/ltx-2-3-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-bf16-1-candle/ltx-2-5-bf16-candle-dev-conv-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-bf16-1-candle/ltx-2-5-bf16-candle-dev-conv-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-bf16-1-candle/ltx-2-5-bf16-candle-dev-conv-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-bf16-1-candle/ltx-2-5-bf16-candle-dev-conv-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-bf16-2-candle/ltx-2-5-bf16-candle-dev-diffvae-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-bf16-2-candle/ltx-2-5-bf16-candle-dev-diffvae-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-bf16-2-candle/ltx-2-5-bf16-candle-distilled-diffvae-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-bf16-2-candle/ltx-2-5-bf16-candle-distilled-diffvae-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-bf16-2-candle/ltx-2-5-bf16-candle-distilled-diffvae-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-bf16-2-candle/ltx-2-5-bf16-candle-distilled-diffvae-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-bf16-3-candle/ltx-2-5-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-bf16-3-candle/ltx-2-5-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-q4-1-mlx/ltx-2-5-q4-mlx-distilled-conv-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-q4-1-mlx/ltx-2-5-q4-mlx-distilled-conv-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-q4-1-mlx/ltx-2-5-q4-mlx-distilled-conv-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-q4-1-mlx/ltx-2-5-q4-mlx-distilled-conv-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-q4-1-mlx/ltx-2-5-q4-mlx-distilled-diffvae-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-q4-1-mlx/ltx-2-5-q4-mlx-distilled-diffvae-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-q4-2-mlx/ltx-2-5-q4-mlx-distilled-diffvae-optimized-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-q4-2-mlx/ltx-2-5-q4-mlx-distilled-diffvae-optimized-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-q8-1-mlx/ltx-2-5-q8-mlx-dev-diffvae-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-q8-1-mlx/ltx-2-5-q8-mlx-dev-diffvae-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-q8-1-mlx/ltx-2-5-q8-mlx-distilled-conv-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-q8-1-mlx/ltx-2-5-q8-mlx-distilled-conv-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-q8-1-mlx/ltx-2-5-q8-mlx-distilled-conv-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-q8-1-mlx/ltx-2-5-q8-mlx-distilled-conv-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-q8-2-mlx/ltx-2-5-q8-mlx-distilled-diffvae-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-q8-2-mlx/ltx-2-5-q8-mlx-distilled-diffvae-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-ltx-2-5-q8-2-mlx/ltx-2-5-q8-mlx-distilled-diffvae-optimized-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-ltx-2-5-q8-2-mlx/ltx-2-5-q8-mlx-distilled-diffvae-optimized-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-mlx-resume-flux2-dev-bf16/flux2-dev-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-mlx-resume-flux2-dev-bf16/flux2-dev-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-mlx-resume-sd3-5-large/sd3-5-large-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-mlx-resume-sd3-5-large/sd3-5-large-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-mlx-resume-sd3-5-large/sd3-5-large-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-mlx-resume-sd3-5-large/sd3-5-large-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-mlx-resume-sd3-5-large/sd3-5-large-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-mlx-resume-sd3-5-large/sd3-5-large-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-mlx-resume-sd3-5-medium/sd3-5-medium-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-mlx-resume-sd3-5-medium/sd3-5-medium-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-mlx-resume-sd3-5-medium/sd3-5-medium-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-mlx-resume-sd3-5-medium/sd3-5-medium-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-mlx-resume-sd3-5-medium/sd3-5-medium-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-mlx-resume-sd3-5-medium/sd3-5-medium-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-final-mlx-resume-wan-2-2-vace-fun-14b-1-progress/wan-2-2-vace-fun-14b-q4-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-final-mlx-resume-wan-2-2-vace-fun-14b-1-progress/wan-2-2-vace-fun-14b-q4-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/anima-base-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-mlx/anima-base-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-mlx/anima-base-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/anima-base-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/anima-base-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-mlx/anima-base-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-mlx/anima-base-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/anima-base-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/anima-base-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-mlx/anima-base-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-mlx/anima-base-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/anima-base-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux-dev-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux-dev-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux-dev-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux-dev-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux-dev-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux-dev-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux-schnell-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux-schnell-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux-schnell-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux-schnell-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux-schnell-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux-schnell-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux2-dev-bf16-mlx-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux2-dev-bf16-mlx-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux2-dev-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux2-dev-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux2-dev-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux2-dev-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux2-klein-9b-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux2-klein-9b-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux2-klein-9b-kv-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux2-klein-9b-kv-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux2-klein-9b-kv-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux2-klein-9b-kv-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux2-klein-9b-kv-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux2-klein-9b-kv-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux2-klein-9b-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux2-klein-9b-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux2-klein-9b-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux2-klein-9b-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux3-klein-base-bf16-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux3-klein-base-bf16-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux3-klein-base-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux3-klein-base-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux3-klein-base-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-mlx/flux3-klein-base-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux3-klein-base-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux3-klein-base-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux3-klein-base-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-mlx/flux3-klein-base-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux3-klein-base-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux3-klein-base-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux3-klein-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-mlx/flux3-klein-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux3-klein-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux3-klein-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux3-klein-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-mlx/flux3-klein-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux3-klein-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux3-klein-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux3-klein-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-mlx/flux3-klein-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-mlx/flux3-klein-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/flux3-klein-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/ideogram-4-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/ideogram-4-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/ideogram-4-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/ideogram-4-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/ideogram-4-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/ideogram-4-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/ideogram-4-turbo-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/ideogram-4-turbo-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/ideogram-4-turbo-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/ideogram-4-turbo-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/ideogram-4-turbo-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/ideogram-4-turbo-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/instantid-realvisxl-bf16-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/instantid-realvisxl-bf16-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/instantid-realvisxl-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/instantid-realvisxl-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/instantid-realvisxl-q4-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/instantid-realvisxl-q4-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/instantid-realvisxl-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/instantid-realvisxl-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/instantid-realvisxl-q8-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/instantid-realvisxl-q8-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/instantid-realvisxl-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/instantid-realvisxl-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/iris-3b-depth-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-mlx/iris-3b-depth-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-mlx/iris-3b-depth-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/iris-3b-depth-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/iris-3b-restore-bf16-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/iris-3b-restore-bf16-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/iris-3b-restore-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/iris-3b-restore-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/krea-2-raw-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/krea-2-raw-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/krea-2-raw-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/krea-2-raw-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/krea-2-raw-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/krea-2-raw-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/krea-2-turbo-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/krea-2-turbo-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/krea-2-turbo-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/krea-2-turbo-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/krea-2-turbo-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/krea-2-turbo-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/ltx-2-5-bf16-mlx-dev-diffvae-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/ltx-2-5-bf16-mlx-dev-diffvae-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/ltx-2-5-bf16-mlx-distilled-conv-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/ltx-2-5-bf16-mlx-distilled-conv-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/ltx-2-5-bf16-mlx-distilled-diffvae-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/ltx-2-5-bf16-mlx-distilled-diffvae-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/ltx-2-5-q4-mlx-dev-diffvae-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/ltx-2-5-q4-mlx-dev-diffvae-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/moss-image-base-default-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/moss-image-base-default-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/moss-image-base-default-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/moss-image-base-default-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/pulid-flux-dev-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-mlx/pulid-flux-dev-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-mlx/pulid-flux-dev-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/pulid-flux-dev-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/pulid-flux-dev-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-mlx/pulid-flux-dev-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-mlx/pulid-flux-dev-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/pulid-flux-dev-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/pulid-flux-dev-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-7549-mlx/pulid-flux-dev-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-7549-mlx/pulid-flux-dev-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/pulid-flux-dev-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/qwen-image-2-1-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/qwen-image-2-1-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/qwen-image-2-1-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/qwen-image-2-1-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/qwen-image-2-1-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/qwen-image-2-1-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/qwen-image-edit-2511-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/qwen-image-edit-2511-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/qwen-image-edit-2511-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/qwen-image-edit-2511-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/qwen-image-edit-2511-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/qwen-image-edit-2511-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/sana-1600m-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/sana-1600m-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/sana-1600m-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/sana-1600m-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/sana-1600m-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/sana-1600m-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/sana-sprint-1600m-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/sana-sprint-1600m-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/sana-sprint-1600m-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/sana-sprint-1600m-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/sana-sprint-1600m-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/sana-sprint-1600m-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/sensenova-u1-8b-infographic-v3-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/sensenova-u1-8b-infographic-v3-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/sensenova-u1-8b-infographic-v3-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/sensenova-u1-8b-infographic-v3-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/sensenova-u1-8b-infographic-v3-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/sensenova-u1-8b-infographic-v3-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-7549-mlx/supra2-img-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-7549-mlx/supra2-img-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f287/flux-dev-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f287/flux-dev-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f287/flux2-klein-9b-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f287/flux2-klein-9b-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f287/krea-2-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f287/krea-2-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f287/krea-2-turbo-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f287/krea-2-turbo-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f287/wan-2-2-t2v-14b-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f287/wan-2-2-t2v-14b-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f287/z-image-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f287/z-image-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f287/z-image-turbo-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f287/z-image-turbo-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363-candle/minimax-h3-image-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f363-candle/minimax-h3-image-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363-candle/minimax-h3-image-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f363-candle/minimax-h3-image-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363-candle/minimax-h3-image-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f363-candle/minimax-h3-image-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363-candle/minimax-h3-image-q4-candle-lora-evidence.json",
        include_str!("../../../docs/calibration/sw-f363-candle/minimax-h3-image-q4-candle-lora-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363-candle/minimax-h3-image-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f363-candle/minimax-h3-image-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363-candle/minimax-h3-image-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f363-candle/minimax-h3-image-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363-candle/minimax-h3-image-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f363-candle/minimax-h3-image-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363-q8/minimax-h3-image-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f363-q8/minimax-h3-image-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363-q8/minimax-h3-image-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f363-q8/minimax-h3-image-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363/minimax-h3-image-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f363/minimax-h3-image-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363/minimax-h3-image-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f363/minimax-h3-image-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363/minimax-h3-image-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f363/minimax-h3-image-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363/minimax-h3-image-q4-mlx-lora-evidence.json",
        include_str!("../../../docs/calibration/sw-f363/minimax-h3-image-q4-mlx-lora-evidence.json"),
    ),
    (
        "docs/calibration/sw-f363/minimax-h3-image-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f363/minimax-h3-image-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-dev-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-dev-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/flux-schnell-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux-schnell-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux-schnell-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-dev-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-dev-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-dev-bf16-mlx-exceeded-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-dev-bf16-mlx-exceeded-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-dev-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-dev-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-dev-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-dev-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-dev-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-dev-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-dev-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-dev-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-dev-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-dev-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-dev-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-dev-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-dev-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-dev-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-dev-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-dev-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-dev-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-dev-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-dev-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-dev-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/flux2-klein-9b-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-kv-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-kv-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/flux2-klein-9b-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/flux2-klein-9b-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-turbo-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-turbo-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-turbo-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-turbo-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-turbo-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-turbo-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-turbo-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-turbo-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-turbo-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-turbo-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-turbo-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-turbo-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-turbo-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-turbo-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-turbo-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-turbo-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-turbo-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-turbo-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-turbo-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-turbo-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ideogram-4-turbo-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ideogram-4-turbo-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v1-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v1-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v1-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v1-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v1-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v1-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v1-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v1-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v1-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v1-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v1-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v1-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v1-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v1-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v1-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v1-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v1-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v1-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v1-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v1-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v1-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v1-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v1-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v1-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v2-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v2-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v2-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v2-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v2-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v2-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v2-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v2-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v2-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v2-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v2-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v2-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v2-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v2-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v2-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v2-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v2-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v2-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v2-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v2-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v2-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v2-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/illustrious-xl-v2-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/illustrious-xl-v2-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/iris-3b-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/iris-3b-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/iris-3b-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/iris-3b-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/iris-3b-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/iris-3b-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/iris-3b-depth-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/iris-3b-depth-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/iris-3b-depth-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/iris-3b-depth-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/iris-3b-depth-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/iris-3b-depth-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/iris-3b-restore-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/iris-3b-restore-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/iris-3b-restore-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/iris-3b-restore-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/iris-3b-restore-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/iris-3b-restore-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/kolors-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/kolors-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/kolors-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/kolors-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/kolors-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/kolors-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/kolors-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/kolors-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/kolors-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/kolors-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/kolors-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/kolors-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/kolors-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/kolors-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/kolors-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/kolors-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/kolors-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/kolors-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/kolors-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/kolors-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/kolors-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/kolors-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/kolors-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/kolors-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-raw-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-raw-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-raw-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-raw-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-raw-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-raw-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-raw-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-raw-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-raw-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-raw-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-raw-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-raw-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-raw-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-raw-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-raw-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-raw-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-raw-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-raw-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-raw-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-raw-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-raw-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-raw-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-raw-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-raw-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/krea-2-turbo-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/krea-2-turbo-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-3-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-3-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-3-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-3-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-3-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-3-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-3-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-3-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-3-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-3-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-3-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-3-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-3-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-3-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-3-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-3-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-5-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-5-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-5-bf16-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/ltx-2-5-bf16-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-5-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-5-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-5-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-5-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-5-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-5-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-5-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-5-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-5-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-5-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-5-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-5-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-5-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-5-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-5-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-5-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-5-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-5-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/ltx-2-5-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/ltx-2-5-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-bf16-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/minimax-h3-bf16-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-q4-candle-lora-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-q4-candle-lora-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-q4-mlx-lora-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-q4-mlx-lora-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-image-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-image-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-ref-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-ref-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-ref-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-ref-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-ref-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-ref-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-ref-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-ref-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-ref-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-ref-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-ref-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-ref-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-ref-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-ref-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-ref-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-ref-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-ref-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-ref-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-ref-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-ref-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-ref-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-ref-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/minimax-h3-ref-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/minimax-h3-ref-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-2-1-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-2-1-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-2-1-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-turbo-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-turbo-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-turbo-bf16-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-2-1-turbo-bf16-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-turbo-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-2-1-turbo-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-turbo-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-turbo-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-turbo-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-turbo-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-turbo-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-turbo-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-turbo-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-2-1-turbo-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-turbo-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-turbo-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-turbo-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-turbo-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-turbo-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-2-1-turbo-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-2-1-turbo-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-2-1-turbo-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-bf16-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-edit-2511-bf16-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-edit-2511-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-lightning-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-lightning-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-lightning-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-lightning-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-lightning-bf16-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-edit-2511-lightning-bf16-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-lightning-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-edit-2511-lightning-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q4-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q4-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q8-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q8-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-edit-2511-lightning-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-q4-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-edit-2511-q4-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-edit-2511-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-edit-2511-q8-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/qwen-image-edit-2511-q8-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/qwen-image-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/qwen-image-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-bf16-mlx-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/realvisxl-bf16-mlx-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-lightning-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-lightning-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-lightning-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-lightning-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-lightning-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-lightning-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-lightning-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-lightning-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-lightning-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-lightning-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-lightning-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-lightning-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-lightning-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-lightning-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-lightning-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-lightning-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-lightning-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-lightning-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-lightning-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-lightning-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-lightning-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-lightning-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-lightning-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-lightning-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/realvisxl-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/realvisxl-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-1600m-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-1600m-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-1600m-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-1600m-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-1600m-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-1600m-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-1600m-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-1600m-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-1600m-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-1600m-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-1600m-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-1600m-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-1600m-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-1600m-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-1600m-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-1600m-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-sprint-1600m-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-sprint-1600m-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-sprint-1600m-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-sprint-1600m-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-sprint-1600m-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-sprint-1600m-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-sprint-1600m-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-sprint-1600m-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-sprint-1600m-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-sprint-1600m-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-sprint-1600m-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-sprint-1600m-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-sprint-1600m-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-sprint-1600m-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sana-sprint-1600m-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sana-sprint-1600m-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/scail2-14b-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/scail2-14b-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/scail2-14b-q4-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/scail2-14b-q4-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/scail2-14b-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/scail2-14b-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/scail2-14b-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/scail2-14b-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/scail2-14b-q8-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/scail2-14b-q8-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/scail2-14b-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/scail2-14b-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-turbo-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-turbo-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-turbo-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-turbo-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-turbo-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-turbo-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-turbo-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-turbo-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-turbo-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-turbo-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-turbo-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-turbo-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-turbo-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-turbo-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-turbo-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-turbo-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-turbo-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-turbo-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-turbo-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-turbo-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-large-turbo-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-large-turbo-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-medium-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-medium-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-medium-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-medium-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-medium-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-medium-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-medium-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-medium-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-medium-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-medium-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-medium-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-medium-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-medium-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-medium-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-medium-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-medium-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-medium-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-medium-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-medium-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-medium-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-medium-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-medium-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sd3-5-medium-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sd3-5-medium-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sdxl-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sdxl-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sdxl-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sdxl-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sdxl-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sdxl-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sdxl-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sdxl-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sdxl-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sdxl-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sdxl-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sdxl-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sdxl-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sdxl-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sdxl-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sdxl-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sdxl-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sdxl-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sdxl-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sdxl-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sdxl-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sdxl-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sdxl-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sdxl-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-bf16-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-bf16-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-fast-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-fast-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-fast-bf16-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-fast-bf16-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-fast-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-fast-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-fast-q4-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-fast-q4-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-fast-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-fast-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-fast-q8-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-fast-q8-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-q4-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-q4-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-q8-mlx-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/sensenova-u1-8b-infographic-v3-q8-mlx-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/supra2-img-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/supra2-img-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/supra2-img-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/supra2-img-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-bf16-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/wan-2-2-bf16-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-i2v-14b-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-i2v-14b-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-i2v-14b-bf16-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/wan-2-2-i2v-14b-bf16-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-i2v-14b-bf16-mlx-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/wan-2-2-i2v-14b-bf16-mlx-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-i2v-14b-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-i2v-14b-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-i2v-14b-q4-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/wan-2-2-i2v-14b-q4-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-i2v-14b-q4-mlx-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/wan-2-2-i2v-14b-q4-mlx-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-i2v-14b-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-i2v-14b-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-i2v-14b-q8-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/wan-2-2-i2v-14b-q8-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-i2v-14b-q8-mlx-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/wan-2-2-i2v-14b-q8-mlx-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-t2v-14b-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-t2v-14b-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-t2v-14b-bf16-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/wan-2-2-t2v-14b-bf16-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-t2v-14b-bf16-mlx-exceeded-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/wan-2-2-t2v-14b-bf16-mlx-exceeded-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-t2v-14b-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-t2v-14b-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-t2v-14b-q4-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/wan-2-2-t2v-14b-q4-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-t2v-14b-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-t2v-14b-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-t2v-14b-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-t2v-14b-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-t2v-14b-q8-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f398/wan-2-2-t2v-14b-q8-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f398/wan-2-2-t2v-14b-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/wan-2-2-t2v-14b-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-edit-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-edit-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-bf16-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-bf16-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-bf16-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-bf16-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-bf16-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-bf16-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-bf16-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-bf16-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-bf16-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-bf16-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-q4-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-q4-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-q4-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-q4-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-q4-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-q4-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-q4-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-q4-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-q4-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-q4-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-q8-candle-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-q8-candle-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-q8-candle-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-q8-candle-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-q8-candle-resident-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-q8-candle-resident-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-q8-mlx-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-q8-mlx-evidence.json"),
    ),
    (
        "docs/calibration/sw-f398/z-image-turbo-q8-mlx-optimized-evidence.json",
        include_str!("../../../docs/calibration/sw-f398/z-image-turbo-q8-mlx-optimized-evidence.json"),
    ),
    (
        "docs/calibration/sw-f410-scail2/scail2-14b-bf16-candle-optimized-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f410-scail2/scail2-14b-bf16-candle-optimized-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-f410-scail2/scail2-14b-bf16-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-f410-scail2/scail2-14b-bf16-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-resident-large/flux-dev-q8-candle-resident-large-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-resident-large/flux-dev-q8-candle-resident-large-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-resident-large/flux-schnell-q8-candle-resident-large-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-resident-large/flux-schnell-q8-candle-resident-large-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-resident-large/flux2-dev-q8-candle-resident-large-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-resident-large/flux2-dev-q8-candle-resident-large-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-resident-large/flux2-klein-9b-q8-candle-resident-large-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-resident-large/flux2-klein-9b-q8-candle-resident-large-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-resident-large/krea-2-raw-q8-candle-resident-large-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-resident-large/krea-2-raw-q8-candle-resident-large-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-resident-large/krea-2-turbo-q8-candle-resident-large-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-resident-large/krea-2-turbo-q8-candle-resident-large-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-resident-large/qwen-image-edit-2511-q8-candle-resident-large-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-resident-large/qwen-image-edit-2511-q8-candle-resident-large-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-resident-large/qwen-image-q8-candle-resident-large-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-resident-large/qwen-image-q8-candle-resident-large-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-resident-large/z-image-edit-q8-candle-resident-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-resident-large/z-image-edit-q8-candle-resident-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-resident-large/z-image-edit-q8-candle-resident-large-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-resident-large/z-image-edit-q8-candle-resident-large-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-resident-large/z-image-q8-candle-resident-large-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-resident-large/z-image-q8-candle-resident-large-evidence.json"
        ),
    ),
    (
        "docs/calibration/sw-resident-large/z-image-turbo-q8-candle-resident-large-evidence.json",
        include_str!(
            "../../../docs/calibration/sw-resident-large/z-image-turbo-q8-candle-resident-large-evidence.json"
        ),
    ),
    (
        "docs/generated/krea-candle-five-rung-sc-11045.json",
        include_str!("../../../docs/generated/krea-candle-five-rung-sc-11045.json"),
    ),
    (
        "docs/generated/ltx-mlx-geometry-sweep-sc-18810.json",
        include_str!("../../../docs/generated/ltx-mlx-geometry-sweep-sc-18810.json"),
    ),
    (
        "docs/generated/ltx-mlx-video-sc-18808.json",
        include_str!("../../../docs/generated/ltx-mlx-video-sc-18808.json"),
    ),
    (
        "docs/generated/memory-calibration-evidence.json",
        include_str!("../../../docs/generated/memory-calibration-evidence.json"),
    ),
    (
        "docs/generated/qwen-candle-five-rung-sc-15817.json",
        include_str!("../../../docs/generated/qwen-candle-five-rung-sc-15817.json"),
    ),
];

// ---------------------------------------------------------------------------------------------
// Architecture facts (LTX-2.5 pipeline geometry).
// ---------------------------------------------------------------------------------------------

/// LTX's video VAE is x32 spatial: one latent token per 32x32 output patch. Mirrors the constant
/// the MLX calibration adapter derives its regressors from
/// (`crates/sceneworks-memory-adapter/src/bin/mlx.rs`).
pub const LTX_LATENT_PATCH_EDGE_PX: u64 = 32;

/// LTX's video VAE is x8 causal temporal: `latent_frames = 1 + ceil((frames - 1) / 8)`. Same
/// source as [`LTX_LATENT_PATCH_EDGE_PX`]; the engine's frame lattice is `frames = 1 + 8k`.
pub const LTX_TEMPORAL_SCALE: u64 = 8;

// ---------------------------------------------------------------------------------------------
// Derivation coefficients.
//
// E3 requires per-term-justified margins, so the two kinds of uncertainty are kept apart:
//
// * COEFFICIENT uncertainty lives INSIDE each coefficient. Every slope below is set at or above
//   the highest slope the retained corpus measures WITHIN one identity cell and regime (pairs that
//   differ only in geometry), so no coefficient sits mid-spread and none of them leans on the
//   margin to stay above the trend.
// * The MLX ALLOCATOR envelope above a phase's ACTIVE peak is the one remaining unmodelled term,
//   and it is the only thing [`ANCHOR_ALLOCATOR_ENVELOPE_MARGIN`] is asked to cover.
//
// Every bound constant also names the TIER it was measured on and why that tier upper-bounds the
// others. The corpus validation test (`derivation_brackets_every_retained_corpus_peak`) is the
// falsifier for all of it.
// ---------------------------------------------------------------------------------------------

/// Conditioning-phase bytes per latent token: the packed video latent plus the Gemma text
/// cross-attention context held in fp32 workspace (4096 f32 lanes x 8 concurrently live per-token
/// tensors). Within-cell retained slopes: 109,944 B/token (`q8 dev/diffvae`) and 130,884 B/token
/// (`bf16 dev/diffvae`). Set at 128 KiB/token, above the highest measured slope.
pub const COND_PER_TOKEN_BYTES: i128 = 131_072;

/// Conditioning-phase bound under deferred materialization: only the projected text embeddings and
/// latent init are resident (the transformer stays unmaterialized), which the retained captures
/// show as geometry-independent (11.73 GB active / 12.02 GB allocator at 57.0M and 130.7M output
/// voxels alike). Bound set above the allocator figure.
///
/// TIER PROVENANCE: measured on `bf16 distilled` captures only. It upper-bounds q8/q4 because in
/// this regime the transformer weights are not resident at all — what is held is the projected text
/// embedding and latent-init workspace in fp32, which weight quantization does not shrink.
pub const COND_DEFERRED_BOUND_BYTES: u64 = 12_900_000_000;

/// Denoise-phase bytes per latent token: the DiT forward's live activation set (residual stream,
/// attention chunk workspace under the declared `attentionChunkSize`, MLP intermediates) at fp32.
/// Within-cell retained slopes: 306,560 (`q8 dev/diffvae`), 328,805 and 329,431 B/token
/// (`bf16 distilled/diffvae`, `bf16 dev/diffvae`). Set at 328 KiB/token, above the highest.
pub const DENOISE_PER_TOKEN_BYTES: i128 = 335_872;

/// Denoise-phase intercept under `bounded_transformer_residency` (window size 1): one resident
/// AvDiT block of the declared 48 plus the bounded attention workspace, replacing the full
/// transformer residency an unwindowed anchor was measured with. The per-token activation slope is
/// unchanged by windowing ([`DENOISE_PER_TOKEN_BYTES`]).
///
/// TIER PROVENANCE: measured on `bf16 distilled` windowed captures only (implied intercept 2.65 GB
/// at both measured token counts). bf16 is the WIDEST tier — one resident AvDiT block is strictly
/// larger at bf16 than at q8/q4 — so this upper-bounds the quantized tiers.
pub const DENOISE_WINDOWED_BASE_BYTES: u64 = 2_650_000_000;

/// Decode-phase bytes per output voxel in the single-pass DIFFVAE regime: concurrently live
/// pixel-space working copies. Every non-tiled decode record in the retained corpus is a diffvae
/// record — single-pass conv decode is UNMEASURED, and the identity/regime guards in
/// [`MemoryAnchor::derive_video_phase_peaks`] keep it out of this law rather than pricing it here.
///
/// Within-cell retained slopes: 30.57 (`q8 dev/diffvae`), 48.92 (`bf16 dev/diffvae`), 62.81 and
/// 62.87 B/voxel (`bf16 distilled/diffvae`). Set at 63 B/voxel — the observed UPPER slope — so the
/// bound cannot cross below the measured trend at large output geometries.
pub const DECODE_PER_VOXEL_BYTES: i128 = 63;

/// Tile-bounded decode WORKSPACE under `bounded_decode` (declared `decodeTileEdge`/`decodeOverlap`):
/// decoder weights plus the tile-sized activation working set, which the declared tile parameters
/// make geometry-independent by construction of the tiling.
///
/// Measured on the two retained tiled captures — `bf16 distilled/conv` 8.23 GB and `q8 dev/conv`
/// 8.26 GB. Both sit at the SAME 130.7M output voxels, so the geometry-independence of this term
/// rests on the tiling contract, not on two measured points; subtracting
/// [`DECODE_TILED_PER_VOXEL_BYTES`] at that geometry leaves an implied workspace of 6.66-6.69 GB
/// and this constant is set above it. bf16 is the widest tier for the decoder weights, so it
/// upper-bounds q8/q4.
pub const DECODE_TILE_WORKSPACE_BYTES: i128 = 7_000_000_000;

/// Tiling bounds the decode WORKSPACE, not the OUTPUT: a tiled decode still materializes the whole
/// output clip, so the tiled decode estimate cannot be a flat constant. This term is
/// architecture-determined rather than fitted — `width x height x frames x 3 RGB channels x 4 bytes`
/// of fp32 pixel space, the widest element the decode path materializes before delivery.
pub const DECODE_TILED_PER_VOXEL_BYTES: i128 = 12;

/// Tile-bounded decode estimate at one output geometry: the geometry-independent workspace plus the
/// output clip the tiling does not bound.
pub const fn decode_tiled_bound_bytes(voxels: i128) -> i128 {
    DECODE_TILE_WORKSPACE_BYTES + DECODE_TILED_PER_VOXEL_BYTES * voxels
}

/// Multiplicative margin applied to every derived phase peak. It covers exactly ONE term: the MLX
/// allocator envelope that sits above a phase's ACTIVE peak (cache retention across phase
/// transitions), observed at up to 15.84% over the binding active phase across the retained corpus.
/// Coefficient uncertainty is NOT covered here — it is priced inside the coefficients above, each
/// of which is set at or above the highest measured within-cell slope.
/// Retained MLX same-cell active-peak recapture spread. Estimated video peaks include this
/// uncertainty once; reclaimable cache is excluded. The worker's policy audits the same value
/// against the retained evidence corpus and asserts equality with this shared derivation input.
pub const MLX_ACTIVE_RECAPTURE_SPREAD: f64 = 0.1260183508475594;

pub const ANCHOR_ALLOCATOR_ENVELOPE_MARGIN: f64 = 0.17;

/// Allowance on a peak scaled past its measured size by [`MemoryAnchor::scale_video_working_set`]:
/// the Candle recapture spread, since the law itself is checked against real renders at the largest
/// offered size.
const VIDEO_WORKING_SET_SCALING_SPREAD: f64 = 0.02;

/// Allowance for the step-to-step spread of a denoise that streams its transformer blocks: 31,042 to
/// 32,642 MiB across one SCAIL-2 render at 1280x704.
const STREAMED_DENOISE_STEP_SPREAD: f64 = 0.05;

/// Weight bytes the engine held on the device while SCAIL-2's Candle bf16 resident anchor was
/// captured: text encoder and CLIP 25,251,948,544, transformer 33,278,377,216, VAE 507,570,124.
///
/// The anchor row's `componentBytes` are file sizes. The engine widens the text encoder from bf16 to
/// f32 on load, and scaling that difference as working memory would price 1280x704 near 99 GiB
/// against 84.5 GiB measured. A recapture on an engine that holds different weights must update it.
const SCAIL2_CANDLE_BF16_HELD_WEIGHT_BYTES: u64 = 59_037_895_884;

/// Validation-only tightness budget: the corpus validation test refuses a derived bound more than
/// this fraction above the measured allocator envelope, so the margins above stay falsifiable
/// instead of quietly widening into a vacuous always-passes bound.
pub const ANCHOR_VALIDATION_TIGHTNESS_BUDGET: f64 = 0.25;

// ---------------------------------------------------------------------------------------------
// Image derivation law — sc-22663, epic 22657 E3.
//
// ONE law for both image lanes, and no fitted coefficient anywhere in it. The two per-lane image
// laws this replaces (sc-22509's candle per-pixel slopes and the feature-end MLX allocator slopes)
// each fitted three coefficients to ONE model's 768x768 -> 1024x1024 pair, then had to refuse every
// other model ("underived"), clamp every request below 768x768 to that geometry, and refuse any
// composition other than the one the anchor was measured in. Every one of those restrictions was a
// consequence of fitting, and every one is gone here because nothing is fitted:
//
//   residue(phase) = measured phase peak − the component bytes RESIDENT in that phase under the
//                    anchor's own regime
//
// is what one retained render says about the phase's ACTIVATION working set, independent of which
// weights happened to be loaded next to it. A request in any regime then re-adds the components
// ITS regime keeps resident in that phase, and scales the residue by ratios that are architecture
// facts and geometry, never fits:
//
//   * decode under `bounded_decode`: the residue splits into a NON-TILING FLOOR carried unscaled
//     and a per-tile part scaled by (decode chunk pixels / image pixels). The floor is what every
//     bounded decode holds whole-image regardless of the tile: the full-image output accumulator
//     and the full-image blend-weight accumulator of the engine's tile blender (`candle-gen/src/
//     vae_tiling.rs::blend_plan` and the Qwen-Image VAE's `tile_blend_tail` at the pinned
//     revision — one `[B, 3, H, W]` buffer in the activation dtype and one `[1, 1, H, W]` f32
//     buffer), so it is `pixels x (3 x batch x activation width + 4)` and needs the activation
//     width fact; without it the whole residue stays unscaled. The chunk is the LARGER of the two
//     bounding models the pinned engines execute, because the law cannot know per provider which
//     one a request runs: Krea 2 Turbo and Qwen-Image tile the VAE ON DEVICE through
//     `gen_core::tiling::split_spatial` (tiles of `edge²` output pixels placed at stride
//     `edge − overlap`, the halo INSIDE the extent), while Z-Image-Turbo and FLUX transfer
//     `(edge − overlap)` output rows of latents to a whole-frame CPU decode
//     (`bounded_host_latent_transfer`), a band of `(edge − overlap) x width` output pixels. The
//     effective tile fraction is therefore never below `(edge − overlap) x width / pixels`;
//   * denoise: the full score tensor — heads x tokens² x activation width, tokens from the request
//     geometry through the VAE scale and patch size plus the conditioning tokens — is separated out
//     of the residue and replaced by the chunk budget x width under `bounded_attention` (capped at
//     the unchunked tensor: a chunk larger than the tensor cannot cost more than the tensor); the
//     rest of the residue scales linearly in tokens;
//   * transformer resident bytes x window / blocks under `bounded_transformer_residency`;
//   * conditioning: the residue scales with the prompt's conditioning tokens over
//     [`DEFAULT_CONDITIONING_TOKENS`], never below 1.0 (a shorter prompt than the records were
//     measured with is not credited);
//   * geometry through token and pixel counts; batch multiplies both.
//
// A missing fact leaves the residue it would have scaled UNSCALED, so the estimate only ever errs
// large: [`ArchitectureFacts::default()`] prices every rung at the shallow composition. There is no
// lower clamp — a 512x512 request prices below the 1024x1024 anchor, as it should — and no refusal
// by composition: a resident request from a staged anchor re-adds the text encoder through denoise
// and decode and prices ABOVE the staged estimate instead of returning `None`.
//
// DOMAIN. A phase whose measured peak is BELOW the component set it is decomposed against has
// left the law's domain: the counters did not see the weights the anchor's regime says were
// resident, so the subtraction says nothing about the activation working set (clamping it to zero
// would read "the counters missed the weights" as "zero activation" and price a windowed denoise
// at the window's weights alone). Such a request returns `None` and the caller keeps its floor.
// Five of the six packaged MLX image anchors are outside the domain today — their
// conditioning-phase active peak is a fraction of the eager resident set they claim, and so is
// their conditioning-phase ALLOCATOR level (the quantity the MLX fit gate admits on), so
// decomposing the allocator envelope instead would not bring one in (see
// `the_packaged_mlx_anchors_are_outside_the_laws_domain` for both censuses). The cause was the
// adapter's capture shape, not the counters (sc-22667, epic 22657 D3): MLX residency is
// request-scoped even under eager materialization, so a window opened on a freshly loaded
// generator measured a cold first request that was still materializing its weights. The
// `z_image_turbo` q4 anchor was re-captured with the window opened above its materialized
// resident set and is in domain (`the_recaptured_z_image_mlx_anchor_is_inside_the_laws_domain`);
// the others enter the domain the same way, one re-capture each.
//
// The measured phase level the law subtracts from is [`MemoryAnchor::phase_active_peak_bytes`],
// the store's byte-bound decomposition. MLX allocator cache is reclaimable and is not added
// to the active-memory prediction. The admission caller carries recapture uncertainty separately.
//
// The identity guards the earlier laws carried (backend lane, LTX pipeline axes, a single-frame
// measured geometry) stay, and so does the anchor-vs-request regime guard: a phase the anchor
// measured under a bounded rung carries that rung's bounded working set and cannot price the same
// phase UNBOUNDED, so such a request is refused; the correspondingly-bounded request reuses the
// bounded residue unscaled (the anchor row records no rung parameters, so the ratio is unknowable
// and "unscaled" is the erring-large choice).
// ---------------------------------------------------------------------------------------------

/// Conditioning-token count assumed when a request states none. The Qwen3 / Qwen2.5-VL text
/// encoders the image lanes condition on cap the prompt at 512 tokens (`max_sequence_length` of
/// the reference pipelines), and the retained calibration records do not carry the prompt length
/// they were measured with, so the cap is the documented stand-in on both sides of the ratio.
pub const DEFAULT_CONDITIONING_TOKENS: u32 = 512;

/// Architecture facts of the model an anchor measures, every one optional: a fact that is `None`
/// leaves the residue it would have scaled unscaled (see the section comment). The worker fills
/// these from the live provider contract; a fixture may fill them from the model's config.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ArchitectureFacts {
    /// Attention heads of the transformer (the score tensor is one `tokens x tokens` matrix per
    /// head).
    pub attention_heads: Option<u32>,
    /// Per-head width. Carried as part of the architecture identity; the score-tensor term is
    /// `heads x tokens²` and does not depend on it.
    pub head_dim: Option<u32>,
    /// Transformer block count — the denominator of the residency-window ratio.
    pub transformer_blocks: Option<u32>,
    /// Latent patch edge (latent pixels per token edge).
    pub patch_size: Option<u32>,
    /// Latent channels. Carried as part of the architecture identity.
    pub latent_channels: Option<u32>,
    /// Output pixels per latent pixel along one edge.
    pub vae_spatial_scale: Option<u32>,
    /// Output frames per latent frame. Still-image anchors measure one frame; carried so a video
    /// anchor can state its temporal scale under the same struct.
    pub vae_temporal_scale: Option<u32>,
    /// Bytes per activation element (2 for bf16/f16, 4 for f32).
    pub activation_dtype_width: Option<u32>,
}

/// The resident byte size of each heavy component of the model an anchor measures, at the anchor's
/// tier — what the law subtracts from a measured phase peak and re-adds per the request's regime.
/// The worker supplies these from the live provider contract's asset facts; an anchor row MAY carry
/// them ([`MemoryAnchor::component_bytes`]) once the extractor can read them off the record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ComponentBytes {
    /// The text/conditioning encoder(s).
    pub conditioning: u64,
    /// The denoising transformer.
    pub transformer: u64,
    /// The latent decoder.
    pub decoder: u64,
}

impl ComponentBytes {
    pub const fn total(self) -> u64 {
        self.conditioning
            .saturating_add(self.transformer)
            .saturating_add(self.decoder)
    }
}

/// The `bounded_decode` tile the request decodes with, in OUTPUT pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeTile {
    pub edge: u32,
    pub overlap: u32,
}

impl DecodeTile {
    /// The output area one ON-DEVICE decode tile materializes: `edge²`. The pinned engine
    /// (`gen_core::tiling::split_spatial` at inference 670dc1f4) places tiles of exactly `edge`
    /// output pixels at a stride of `edge − overlap`, with the overlap halo INSIDE the tile extent,
    /// so the halo is not added on top.
    pub const fn area(self) -> i128 {
        let edge = self.edge as i128;
        edge * edge
    }

    /// The output stride between tiles, `edge − overlap`; `None` when the overlap is not below the
    /// edge (the engines refuse such a tuple, and so does the law).
    pub const fn stride(self) -> Option<u32> {
        if self.overlap < self.edge {
            Some(self.edge - self.overlap)
        } else {
            None
        }
    }

    /// The output-pixel band one HOST-TRANSFER bounded decode holds on the device at a time:
    /// `(edge − overlap)` output rows across the full request width. Z-Image-Turbo and FLUX bound
    /// their decode this way (`bounded_host_latent_transfer` at the pinned revision: the tuple's
    /// difference is the output stride, converted to latent rows and transferred to a whole-frame
    /// CPU decode). `None` when the overlap is not below the edge.
    pub const fn host_transfer_band(self, request_width: u32) -> Option<i128> {
        match self.stride() {
            Some(stride) => Some(stride as i128 * request_width as i128),
            None => None,
        }
    }

    /// The decode chunk the law scales the per-tile decode residue by: the LARGER of the on-device
    /// tile ([`Self::area`]) and the host-transfer band ([`Self::host_transfer_band`]), because the
    /// law cannot know per provider which bounding model the request executes and the larger one
    /// errs large. Callers cap it at the request's own pixel count.
    pub const fn chunk_pixels(self, request_width: u32) -> Option<i128> {
        match self.host_transfer_band(request_width) {
            Some(band) => {
                let area = self.area();
                Some(if band > area { band } else { area })
            }
            None => None,
        }
    }
}

/// The regime the graded request executes in: the residency shape plus the parameters of each
/// engaged bounded rung. `None` on a rung means the rung is not engaged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RequestRegime {
    /// `staged_residency` engaged: the text encoder is dropped before denoise, the transformer
    /// before decode. `false` runs whole-model resident through every phase.
    pub staged: bool,
    /// `bounded_decode` engaged with this tile.
    pub decode_tile: Option<DecodeTile>,
    /// `bounded_attention` engaged with this many concurrently materialized score elements.
    pub attention_chunk_scores: Option<u64>,
    /// `bounded_transformer_residency` engaged with this many resident blocks.
    pub transformer_window: Option<u32>,
}

impl RequestRegime {
    /// The shallow staged composition — `staged_residency` and nothing deeper.
    pub const fn staged() -> Self {
        Self {
            staged: true,
            decode_tile: None,
            attention_chunk_scores: None,
            transformer_window: None,
        }
    }

    /// The whole-model resident composition.
    pub const fn resident() -> Self {
        Self {
            staged: false,
            decode_tile: None,
            attention_chunk_scores: None,
            transformer_window: None,
        }
    }
}

/// One still-image workload for [`MemoryAnchor::derive_phase_peaks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageDeriveRequest {
    pub width: u32,
    pub height: u32,
    pub batch: u32,
    /// Conditioning tokens the prompt encodes to; [`DEFAULT_CONDITIONING_TOKENS`] when unknown.
    /// Enters the joint-attention sequence length (so the score tensor and the token-linear
    /// denoise residue see it) and scales the conditioning residue by
    /// `tokens / DEFAULT_CONDITIONING_TOKENS`, never below 1.0: the retained records do not carry
    /// the prompt length they were measured with, so a shorter prompt is not credited.
    pub conditioning_tokens: Option<u32>,
    pub regime: RequestRegime,
}

impl ImageDeriveRequest {
    pub const fn new(width: u32, height: u32, regime: RequestRegime) -> Self {
        Self {
            width,
            height,
            batch: 1,
            conditioning_tokens: None,
            regime,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Variant/decoder component deltas — epic 22505 feature-end fix round (E2).
//
// An unmeasured `(transformer variant, decoder)` cell of an anchored `(model, tier, lane)` is
// priced from a SIBLING anchor of the same `(model, tier, lane)` plus deltas computed from the
// shipped weights file inventory: the variant's adapter/refiner file sizes and the decoder's
// weight file sizes, exactly as E2 states. The rule is deliberately one-directional and
// conservative:
//
//   * the delta ADDS the full file size of every component the TARGET cell materializes and the
//     sibling's cell does not. What each variant materializes is read off the ENGINE, not off the
//     variant's name: `mlx_ltx25.rs::configured_spec` pushes `DEV_ADAPTER` (the distillation LoRA)
//     only under `variant == Dev`, and `video_jobs/ltx.rs::resolve_ltx_distill_adapter` returns
//     `None` for LTX-2.5 Distilled because the distilled checkpoint already carries the
//     refinement. So the DEV row prices the LoRA, the DISTILLED row crosses nothing, and the stock
//     `enhancer/` directory — inserted into `spec.components` for BOTH variants — cancels out of
//     both. [`LTX25_VARIANT_DELTA_COMPONENTS`] mirrors that materialization and
//     `ltx25_variant_delta_matches_the_engine_materialization` cross-checks the store against it;
//     the decoder rows price the target decoder's weight files;
//   * a legitimately EMPTY crossing is carried as an explicit zero-byte row, not as a missing row.
//     The two say different things to [`MemoryAnchorStore::derive_video_phase_peaks_for_cell`]: a
//     missing row means "this axis is unpriced, refuse the sibling", a zero row means "crossing
//     this axis costs nothing", and collapsing them would make an honestly-free crossing
//     unreachable. A zero row still recomputes: it must name no files AND declare zero bytes, so a
//     nonzero row cannot be zeroed into one (its `files` would still sum nonzero);
//   * it subtracts NOTHING for components the sibling has and the target lacks. Subtracting
//     would assume the sibling's component was fully resident inside the phase peak being
//     re-priced — an assumption the retained evidence cannot certify (the MLX allocator retains
//     cache across phases, so a sibling-only component's bytes may or may not sit under the
//     measured level), and getting it wrong under-estimates, which is the OOM direction. Adding
//     only ever over-estimates.
//
// The byte values are BOUND, not trusted: every [`ComponentDelta`] row cites the shipped
// inventory file ([`PACKAGED_WEIGHTS_FILE_INVENTORIES`]) by digest and names the exact files it
// sums, and `validate_component_delta` recomputes the sum from the compiled-in inventory — a
// doctored or zeroed delta fails the load, and the zero-delta mutation reds
// `an_unmeasured_variant_cell_derives_from_the_sibling_anchor_plus_the_bound_delta`.
// ---------------------------------------------------------------------------------------------

/// Validation-only tightness of sibling+delta active estimates, including recapture uncertainty.
/// The retained leave-one-out bound is 23.88% above its active peak (bf16 distilled/conv
/// 1280x704, imc-4e1b3a02a6ced3434824). Round up to the next percentage point. This constrains
/// the estimate in tests; it is never an additional admission allowance.
pub const ANCHOR_DELTA_VALIDATION_TIGHTNESS_BUDGET: f64 = 0.24;

/// Shipped weights file inventories the component deltas cite, compiled in for the same reason
/// the retained corpora are: a delta's byte value must be recomputable from bytes this build
/// carries, not from whatever the file on disk currently says. The inventory records per-file
/// sizes of a pinned artifact revision (immutable content, so the sizes cannot drift).
pub const PACKAGED_WEIGHTS_FILE_INVENTORIES: &[(&str, &str)] = &[(
    "config/ltx25-weights-file-inventory.json",
    include_str!("../../../config/ltx25-weights-file-inventory.json"),
)];

/// What each LTX-2.5 transformer variant materializes beyond the components its sibling ALSO
/// loads, keyed by the component's top-level directory in the shipped bundle.
///
/// This is a MIRROR of the engine, held here because `sceneworks-core` cannot depend on the worker
/// or the capture arm, and because a variant delta keyed on anything other than the engine's real
/// materialization is silently wrong in the OOM direction. The two authorities:
///
///   * `crates/sceneworks-memory-adapter/src/bin/mlx_ltx25.rs::configured_spec` pushes
///     `DEV_ADAPTER` — the `distilled_lora/` file — onto `spec.adapters` only under
///     `variant == TransformerVariant::Dev`, and inserts the `enhancer` component for BOTH
///     variants (so the enhancer cancels and is not listed here for either);
///   * `crates/sceneworks-worker/src/video_jobs/ltx.rs::resolve_ltx_distill_adapter` returns
///     `None` for `Ltx25TransformerVariant::Distilled`, whose checkpoint already carries the
///     refinement, and resolves the manifest's `distilledLora` co-requisite for dev.
///
/// `ltx25_variant_delta_components_mirror_the_engine_source` cross-checks this table against those
/// two source files, and `ltx25_variant_delta_matches_the_engine_materialization` checks the
/// shipped delta rows against this table — so re-inverting the mapping reds, in either place.
pub const LTX25_VARIANT_DELTA_COMPONENTS: &[(&str, &[&str])] =
    &[("dev", &["distilled_lora"]), ("distilled", &[])];

/// The pipeline axis a component delta re-prices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentDeltaAxis {
    TransformerVariant,
    Decoder,
}

/// Where a delta's byte value comes from: a shipped inventory file, cited by digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ComponentDeltaSource {
    /// Repo-relative path of the inventory; must be a compiled-in inventory.
    pub path: String,
    /// SHA-256 of that file's bytes at extraction time.
    pub sha256: String,
}

/// One `(model, lane, tier, axis, target value)` component delta: the bytes added when deriving a
/// cell whose `axis` equals `to` from a sibling anchor whose `axis` differs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ComponentDelta {
    pub id: String,
    pub model_id: String,
    pub backend: AnchorBackend,
    pub tier: String,
    pub axis: ComponentDeltaAxis,
    /// The target cell's value on `axis` (store-key spelling, e.g. `distilled` / `conv`).
    pub to: String,
    /// The summed size of `files`, recomputed from the cited inventory at load.
    pub bytes: u64,
    /// The inventory paths summed into `bytes` — the component's shipped weight files.
    pub files: Vec<String>,
    pub source: ComponentDeltaSource,
}

// ---------------------------------------------------------------------------------------------
// Store schema.
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MemoryAnchorStore {
    pub schema_version: u32,
    pub anchors: Vec<MemoryAnchor>,
    /// Catalog cells the retained evidence cannot anchor (sc-22510). This is the store's SECOND
    /// entry kind, not a comment: a `(model, tier, backend lane)` the corpus never measured with a
    /// per-phase decomposition is derived from architecture facts alone, and saying so explicitly
    /// is what makes "unmeasured" distinguishable from "missing row". `default` so a store written
    /// before the migration still parses.
    #[serde(default)]
    pub analytic_only: Vec<AnalyticOnlyEntry>,
    /// Variant/decoder component deltas (epic 22505 E2, feature-end fix round): the bound byte
    /// costs the sibling-anchor fall-through of
    /// [`MemoryAnchorStore::derive_video_phase_peaks_for_cell`] adds for an unmeasured pipeline
    /// cell. `default` so a store written before the migration still parses.
    #[serde(default)]
    pub component_deltas: Vec<ComponentDelta>,
    /// Measured LOWER BOUNDS from captures a physical-footprint hard stop ended (sc-22738, epic
    /// 22723). This is the store's THIRD entry kind and the only one whose evidence is a render
    /// that did NOT complete: see [`ExceededBound`]. `default` so a store written before the
    /// migration still parses.
    #[serde(default)]
    pub exceeded_bounds: Vec<ExceededBound>,
    /// The cell's REGIME anchors (SW-F363): its resident, fully optimized and LoRA renders, each
    /// planned as `<cell>:<regime>` in `config/memory-calibration-plan.json` — the two-anchor
    /// memory-evidence rule's lowest- and highest-memory fits plus one overlay witness. Recorded and
    /// validated exactly as an anchor is, but never consulted by a lookup: the derivation reads
    /// [`Self::anchors`] alone, so a regime row cannot shadow the cell's derivation anchor. One row
    /// per (model, tier, backend lane, transformer variant, decoder, regime). Absent when empty, so
    /// a store written before it existed parses and round-trips byte-identically.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regime_anchors: Vec<MemoryAnchor>,
    /// Sampled accounting observations, NEVER input to the legacy residency/allocator laws.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observed_operating_envelopes: Vec<ObservedOperatingEnvelope>,
    /// Training anchor rows (`SW-7422` / `MMA-6`, `E1`, `E2`): measured resident and optimized
    /// peaks per trainable model quant, scaled by resolution × batch, adapter rank, ranks per
    /// busiest device, and REPA teacher with zero model-file reads at runtime.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub training_anchors: Vec<TrainingMemoryAnchor>,
    /// Measured resident and optimized anchors for LLM and vision-language model quants
    /// (`SW-7421` / `MMA-5`, `E1`, `E2`). Absent when empty so stores written before it existed
    /// parse and round-trip byte-identically.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub llm_vlm_anchors: Vec<LlmVlmAnchor>,
    /// Measured audio anchors (YuE, YuE2, SheetSage2 transcription — `SW-7423` / `MMA-7`, `E1`,
    /// `E2`). Two anchors per model quant (`resident` and `optimized`, or `resident_and_optimized`),
    /// scaled linearly in tokens at runtime without reading model files or loader-closure currency.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audio_anchors: Vec<AudioMemoryAnchor>,
}

/// Exact executed recipe identity. Hashes bind actual native structs, not requested profiles.
/// Matching this identity does not turn an accounting observation into a capacity guarantee.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ObservedExecutionRecipe {
    pub schema_version: u32,
    pub backend: AnchorBackend,
    pub provider: String,
    pub tier: String,
    pub actual_load_spec_sha256: String,
    pub actual_generation_request_sha256: String,
    pub invocation_request_sha256: String,
    pub measured_strategy_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OwnedProcessAccountingPhase {
    pub dedicated_peak_bytes: u64,
    pub shared_peak_bytes: u64,
    pub total_committed_peak_bytes: u64,
    pub samples: u64,
    pub first_sample_ms: u64,
    pub last_sample_ms: u64,
    pub max_gap_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OwnedProcessAccountingPhases {
    pub load: OwnedProcessAccountingPhase,
    pub conditioning: OwnedProcessAccountingPhase,
    pub denoise: OwnedProcessAccountingPhase,
    pub decode: OwnedProcessAccountingPhase,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_upsampling: Option<OwnedProcessAccountingPhase>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OwnedProcessAccountingIdentity {
    pub pid: u32,
    pub started_at: String,
    pub executable: String,
    pub luid: String,
    pub physical_gpu_id: String,
    pub gpu_uuid: String,
    pub pci_bus_id: String,
    pub logical_cuda_ordinal: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OwnedProcessAccountingSampling {
    pub interval_ms: u64,
    pub max_allowed_gap_ms: u64,
    pub max_allowed_read_skew_ms: u64,
    pub max_observed_read_skew_ms: u64,
    pub lossless_peak_claim: bool,
}

/// Unit serializes as JSON null; non-null counters cannot deserialize into unavailable metrics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UnavailableAccountingMetrics {
    pub physical_resident_bytes: (),
    pub active_bytes: (),
    pub allocator_bytes: (),
}

/// Windows process accounting is not physical residency, allocator activity, or an upper bound
/// on all CUDA demand. Independent peaks are not additive. Shared accounting is not proof of
/// physical spill. No method on this type yields a legacy active/allocator peak or a fit verdict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OwnedProcessAccountingEvidence {
    pub schema_version: u32,
    pub kind: String,
    pub source: String,
    pub semantics: String,
    pub attribution: String,
    pub physical_residency_claim: bool,
    pub allocator_activity_claim: bool,
    pub device_total_delta_attribution_claim: bool,
    pub exclusive_throughput_claim: bool,
    pub sampling: OwnedProcessAccountingSampling,
    pub identity: OwnedProcessAccountingIdentity,
    pub physical_nodes: Vec<u32>,
    pub phases: OwnedProcessAccountingPhases,
    pub overall: OwnedProcessAccountingPhase,
    pub unavailable_metrics: UnavailableAccountingMetrics,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AccountingObservationSource {
    pub path: String,
    pub sha256: String,
    pub record_id: String,
}

/// A source-bound observed execution, kept separate from analytic residency anchors. Exact recipe
/// lookup is observation-only: changing geometry, artifacts, request or native choices is outside
/// its domain. Fit/admission additionally requires independently observed operating conditions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ObservedOperatingEnvelope {
    pub id: String,
    pub model_id: String,
    pub recipe: ObservedExecutionRecipe,
    pub accounting: OwnedProcessAccountingEvidence,
    pub operating_conditions: ObservedOperatingConditions,
    pub source: AccountingObservationSource,
}

/// Admission-instant foreign/headroom snapshot; not a phase minimum or a reservation guarantee.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ObservedOperatingConditions {
    pub schema_version: u32,
    pub sharing_mode: String,
    pub physical_gpu_id: String,
    pub gpu_uuid: String,
    pub pci_bus_id: String,
    pub observed_at: String,
    pub total_device_bytes: u64,
    pub free_device_bytes: u64,
    pub foreign_dedicated_bytes: u64,
    pub foreign_process_count: u64,
    pub foreign_max_process_bytes: u64,
    pub foreign_process_limit_bytes: u64,
    pub foreign_total_limit_bytes: u64,
    pub observation_scope: String,
    pub fit_authorization: bool,
    pub exclusive_throughput_claim: bool,
    pub physical_residency_claim: bool,
}

fn accounting_timestamp_valid(value: &str) -> bool {
    let bytes = value.as_bytes();
    if !(22..=30).contains(&bytes.len())
        || !bytes.iter().enumerate().all(|(index, byte)| match index {
            4 | 7 => *byte == b'-',
            10 => *byte == b'T',
            13 | 16 => *byte == b':',
            19 => *byte == b'.',
            end if end == bytes.len() - 1 => *byte == b'Z',
            _ => byte.is_ascii_digit(),
        })
    {
        return false;
    }
    let number = |start, end| value[start..end].parse::<u32>().unwrap_or(0);
    let year = number(0, 4);
    let month = number(5, 7);
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        _ => 0,
    };
    year > 0
        && number(8, 10) > 0
        && number(8, 10) <= days
        && number(11, 13) < 24
        && number(14, 16) < 60
        && number(17, 19) < 60
}

impl OwnedProcessAccountingEvidence {
    pub fn validate(&self) -> Result<(), String> {
        let identity = &self.identity;
        let luid_parts: Vec<_> = identity.luid.split('_').collect();
        let luid_valid = luid_parts.len() == 2
            && luid_parts.iter().all(|part| {
                part.len() == 10
                    && part.starts_with("0x")
                    && part[2..].bytes().all(|byte| byte.is_ascii_hexdigit())
            });
        if self.schema_version != 1
            || self.kind != "flux3_owned_process_memory_accounting_v1"
            || self.source != "Windows GPU Process Memory performance counters"
            || self.semantics
                != "sampled per-process dedicated/shared/total-committed accounting; not physical residency or CUDA active/reserved allocator bytes"
            || self.attribution
                != "own PID/start-time/executable and CUDA adapter LUID; includes any cross-process-shared allocations charged to this process"
            || self.physical_residency_claim
            || self.allocator_activity_claim
            || self.device_total_delta_attribution_claim
            || self.exclusive_throughput_claim
            || self.sampling.interval_ms != 200
            || self.sampling.max_allowed_gap_ms != 1500
            || self.sampling.max_allowed_read_skew_ms != 250
            || self.sampling.max_observed_read_skew_ms > 250
            || self.sampling.lossless_peak_claim
            || identity.pid == 0
            || identity.logical_cuda_ordinal != 0
            || !luid_valid
            || !matches!(identity.physical_gpu_id.as_str(), "0" | "1")
            || !identity
                .gpu_uuid
                .strip_prefix("GPU-")
                .is_some_and(|suffix| {
                    !suffix.is_empty()
                        && suffix
                            .bytes()
                            .all(|byte| byte.is_ascii_hexdigit() || byte == b'-')
                })
            || identity.pci_bus_id.len() != 16
            || !identity
                .pci_bus_id
                .bytes()
                .enumerate()
                .all(|(index, byte)| match index {
                    8 | 11 => byte == b':',
                    14 => byte == b'.',
                    15 => (b'0'..=b'7').contains(&byte),
                    _ => byte.is_ascii_hexdigit(),
                })
            || !accounting_timestamp_valid(&identity.started_at)
            || [
                &identity.executable,
                &identity.physical_gpu_id,
                &identity.gpu_uuid,
                &identity.pci_bus_id,
            ]
            .iter()
            .any(|value| value.trim().is_empty())
            || self.physical_nodes.is_empty()
            || self
                .physical_nodes
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != self.physical_nodes.len()
        {
            return Err("invalid owned-process accounting semantics, sampling or identity".into());
        }
        let overall = &self.overall;
        let mut phases = vec![&self.phases.load];
        if let Some(prompt) = &self.phases.prompt_upsampling {
            phases.push(prompt);
        }
        phases.extend([
            &self.phases.conditioning,
            &self.phases.denoise,
            &self.phases.decode,
        ]);
        for phase in std::iter::once(overall).chain(phases.iter().copied()) {
            let span = phase.last_sample_ms.saturating_sub(phase.first_sample_ms);
            if phase.samples < 2
                || phase.last_sample_ms <= phase.first_sample_ms
                || phase.max_gap_ms == 0
                || phase.max_gap_ms > 1500
                || phase.max_gap_ms > span
                || span > phase.max_gap_ms.saturating_mul(phase.samples - 1)
            {
                return Err("invalid owned-process phase coverage or sample gap".into());
            }
            if phase.first_sample_ms < overall.first_sample_ms
                || phase.last_sample_ms > overall.last_sample_ms
                || phase.dedicated_peak_bytes > overall.dedicated_peak_bytes
                || phase.shared_peak_bytes > overall.shared_peak_bytes
                || phase.total_committed_peak_bytes > overall.total_committed_peak_bytes
                || phase.samples > overall.samples
            {
                return Err("owned-process overall does not cover its phases".into());
            }
        }
        if phases
            .windows(2)
            .any(|pair| pair[0].last_sample_ms != pair[1].first_sample_ms)
        {
            return Err(
                "owned-process phase boundaries lack a synchronized shared endpoint".into(),
            );
        }
        Ok(())
    }
}

/// A MEASURED LOWER BOUND on one cell's peak: the request reached `observed_footprint_bytes` of
/// kernel physical footprint on a host of `host_memory_bytes` and was terminated by the capture
/// guard before it finished (sc-22738, epic 22723 E4/E5).
///
/// WHY THIS IS EVIDENCE AND NOT A DROPPED CAPTURE. Before this row existed a footprint hard stop
/// stamped nothing at all: `measure-memory-catalog.mjs` recorded `capture_failed`, the store kept
/// no trace, and production kept admitting the very request that had just been killed — the
/// `bernini:bf16:mlx` 848x480x49 render that ran 72 minutes and reached 97,147,294,328 bytes
/// before the guard stopped it mid-decode. The run learned the single most decision-relevant fact
/// about the cell (its peak is AT LEAST that), and the pipeline threw it away.
///
/// WHAT IT CLAIMS, AND WHAT IT DELIBERATELY DOES NOT. It claims one inequality — `peak >=
/// observed_footprint_bytes` at this geometry — and nothing else. It is NOT a phase decomposition,
/// NOT a point a law may fit, and NOT a substitute for a [`MemoryAnchor`]: it prices no estimate,
/// widens no envelope and enters no derivation. Its ONLY consumer is the pre-load refusal
/// ([`ExceededBound::required_bytes`]), which is why every field it carries is either identity or
/// the inequality's own terms.
///
/// IT IS RETIRED ONLY BY RE-MEASUREMENT (sc-22738). A LATER completed capture of the same cell —
/// same identity axes, geometry covering the bound's, on a host no larger than the one that was
/// stopped — supersedes it: `scripts/extract-memory-anchors.mjs` (`retainExceededBounds`) drops
/// the bound from the store and the anchor stands in its place. A later stop at the same geometry
/// replaces the earlier bound rather than sitting beside it. Stops at other geometries all stay,
/// each the strongest true inequality for its own point. Nothing else lifts a bound.
///
/// IT BINDS REGARDLESS OF CURRENCY (sc-22738). The bound carries the same
/// [`AnchorSource::loader_closure_digest`] an anchor does, and for the same reason: so the probe
/// tooling can tell when the loader that produced it has moved and the cell is worth stopping at
/// again — the runner (`measure-memory-catalog.mjs`) then classifies the cell runnable and the
/// MLX memory adapter's pre-load refusal lets it through to the guarded capture, whose outcome
/// supersedes the bound as above. The runtime never reads that key. A bound whose closure has
/// moved refuses exactly what it refused the day it was measured, because the alternative — a
/// shared-engine fix silently re-admitting the very request a host was already unable to finish —
/// is the failure the bound exists to prevent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExceededBound {
    pub id: String,
    pub model_id: String,
    pub model_family: String,
    pub route: String,
    pub provider: String,
    pub backend: AnchorBackend,
    pub tier: String,
    pub transformer_variant: Option<Ltx25TransformerVariant>,
    pub decoder: Option<Ltx25Decoder>,
    /// SW-F363: the regime row whose capture the guard stopped, `None` for a cell's base row.
    /// A regime stop bounds THAT composition (a resident or LoRA render outweighs the cell's own),
    /// so [`MemoryAnchorStore::binding_exceeded_bound`] never consults it; it is carried so the
    /// probe tooling stops re-booking the regime row. Bound to the source entry's
    /// `target.anchorRegime` in both directions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regime: Option<AnchorRegime>,
    pub mode: String,
    pub overlay: Option<String>,
    pub reference_count: u32,
    pub load_shape: AnchorLoadShape,
    pub geometry: AnchorGeometry,
    /// The kernel `phys_footprint` of the guarded process group at the sample that tripped the
    /// hard stop. The cell's true peak is at or above this: the render was still allocating.
    pub observed_footprint_bytes: u64,
    /// The guard's hard-stop ceiling for that run, carried so a reader can see how far past it the
    /// group had already gone in one sampling interval.
    pub ceiling_bytes: u64,
    /// Whole-host memory of the capture host. Recorded because the inequality is only interesting
    /// relative to a budget, and a bound measured on a smaller host must not read as a claim about
    /// a larger one.
    pub host_memory_bytes: u64,
    /// The guard's own hard-stop reason, verbatim.
    pub reason: String,
    pub source: AnchorSource,
}

impl ExceededBound {
    /// Match the same model, pipeline, route and covered geometry. The caller decides which
    /// measured composition is applicable to its request.
    pub fn matches_request(&self, query: ExceededBoundQuery<'_>) -> bool {
        self.model_id == query.model_id
            && query
                .model_family
                .is_none_or(|family| self.model_family == family)
            && query.route.is_none_or(|route| self.route == route)
            && self.provider == query.provider
            && self.backend == query.backend
            && self.tier == query.tier
            && self.transformer_variant == query.transformer_variant
            && self.decoder == query.decoder
            && self.mode == query.mode
            && self.overlay.as_deref() == query.overlay
            && self.reference_count == query.reference_count
            && self.covers_geometry(query.width, query.height, query.frames)
    }

    /// Whether a request at `(width, height, frames)` is at or above the geometry this bound was
    /// measured at, on every axis. Monotonicity is the whole claim: a render that already needed
    /// at least X bytes at this geometry cannot need less at a strictly larger one. A request
    /// SMALLER on any axis is outside the bound and takes no refusal from it.
    pub const fn covers_geometry(&self, width: u32, height: u32, frames: u32) -> bool {
        width >= self.geometry.width
            && height >= self.geometry.height
            && frames >= self.geometry.frames
    }

    /// What a host must be able to give this request before it may be admitted: the measured lower
    /// bound plus the lane's activation headroom.
    ///
    /// The headroom term is not padding. The footprint reading is a LOWER bound taken at the
    /// instant the guard fired — for the Bernini capture, mid-VAE-decode on a curve that had just
    /// climbed 18 GiB in under a second — so admitting at exactly the bound would admit a render
    /// already known to want more. Charging the lane's ordinary activation allowance on top is the
    /// same term every floor candidate already carries, applied to a peak the measurement proved
    /// rather than to one an estimate guessed.
    pub const fn required_bytes(&self, headroom_bytes: u64) -> u64 {
        self.observed_footprint_bytes.saturating_add(headroom_bytes)
    }

    /// Whether this bound refuses a host — the whole decision, stated once so production and the
    /// capture-side mirror cannot drift.
    ///
    /// TWO disjuncts, and the FIRST is the load-bearing one:
    ///
    /// * **A host no larger than the one that failed.** This is what the measurement literally
    ///   says: a machine of `host_memory_bytes` ran this render and could not finish it. Nothing
    ///   about a same-sized machine makes it likelier to succeed, so it is refused outright. This
    ///   disjunct is the reason the fix bites at all — the Bernini stop was taken on the same
    ///   128 GiB Mac that would otherwise queue the render again, and a footprint-versus-budget
    ///   comparison alone would have re-admitted it: 90.5 GiB plus the lane's 16 GiB allowance is
    ///   106.5 GiB, which an idle 128 GiB host appears to have.
    /// * **A larger host that cannot currently carry the requirement.** A bigger machine MIGHT
    ///   finish this render, so it is graded on what it can actually offer right now rather than
    ///   refused on the strength of a smaller host's failure.
    ///
    /// `host_total_bytes` is the budget's own physical ceiling, which on the MLX lane can be the
    /// allocator's limit rather than `hw.memsize` — i.e. at or below the figure a bound records.
    /// The comparison is deliberately left inclusive-and-conservative there: erring towards
    /// refusal on a host of ambiguous size is the direction that does not take the machine down.
    pub const fn refuses_host(
        &self,
        host_total_bytes: u64,
        effective_bytes: u64,
        headroom_bytes: u64,
    ) -> bool {
        host_total_bytes <= self.host_memory_bytes
            || effective_bytes < self.required_bytes(headroom_bytes)
    }
}

/// The identity a request presents to [`MemoryAnchorStore::binding_exceeded_bound`]. Every conjunct is
/// an axis a [`MemoryAnchor`] lookup also keys on, for the same reason: a bound measured on one
/// provider, mode or pipeline cell says nothing about another's.
#[derive(Debug, Clone, Copy)]
pub struct ExceededBoundQuery<'a> {
    pub model_id: &'a str,
    /// The two axes only a CATALOG resolution can state. Production always states both — the
    /// worker has resolved the catalog family and the engine route before it asks — and the
    /// capture-side mirror in the memory adapter states neither, because a capture plan names a
    /// provider and a model id and there is no catalog inside the adapter binary to resolve them
    /// from.
    ///
    /// `None` is therefore "this caller cannot state the axis", not a wildcard for anyone: both
    /// are redundant with axes already graded — the catalog family is a function of `model_id`,
    /// and the route of `provider` — so omitting them narrows nothing that `model_id`, `provider`,
    /// `backend` and `tier` have not already pinned. A caller that CAN state them must, so a
    /// mis-resolved route cannot borrow another cell's bound.
    pub model_family: Option<&'a str>,
    pub route: Option<&'a str>,
    pub provider: &'a str,
    pub backend: AnchorBackend,
    pub tier: &'a str,
    pub transformer_variant: Option<Ltx25TransformerVariant>,
    pub decoder: Option<Ltx25Decoder>,
    pub mode: &'a str,
    pub overlay: Option<&'a str>,
    pub reference_count: u32,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
}

/// Why a cell is analytic-only, strongest evidence first. The variant names the BEST evidence that
/// exists for the cell — never a phase decomposition, or it would be an anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalyticOnlyBasis {
    /// A retained render measures the cell's overall allocator envelope but no per-phase split.
    MeasuredEnvelope,
    /// The pinned MLX provider publishes measured component/stage byte constants.
    ProviderMeasuredConstants,
    /// The model's backend block publishes a `memoryStrategyContract` (sc-22666, epic 22657 E5):
    /// no render is retained for the cell, but the contract's per-rung declaration plus the image
    /// law's ratios price every rung of the ladder from the manifest row, so the cell's estimate
    /// is a CONTRACT-ONLY per-rung ladder rather than one manifest scalar repeated.
    ContractEstimate,
    /// The catalog manifest declares a `measured: true` per-tier envelope.
    ManifestTierDeclaration,
    /// Nothing measured covers the cell at all.
    NoRetainedEvidence,
}

/// Provenance for an analytic-only classification.
///
/// Unlike [`AnchorSource`] this is NOT a byte-exact handshake against compiled-in evidence: an
/// analytic-only row feeds no derivation, so it carries provenance a reader can follow rather than
/// a digest the estimate depends on. Evidence living outside this repo (the pinned inference
/// revision's provider constants) is named by `repo` + `revision` precisely because it cannot be
/// compiled in and re-hashed here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnalyticOnlyEvidence {
    /// `None` for this repository; otherwise the foreign repo the path is relative to.
    pub repo: Option<String>,
    /// The revision the foreign path was read at — required whenever `repo` is set, so a foreign
    /// citation can never mean "whatever that repo holds now".
    pub revision: Option<String>,
    pub path: String,
    pub sha256: String,
    pub record_id: Option<String>,
    pub envelope_bytes: Option<u64>,
    /// Named scalars carried verbatim as text (declared GB, provider byte constants), so a value
    /// cannot change meaning through float re-formatting between the generator and this parser.
    pub values: Option<BTreeMap<String, String>>,
}

/// One catalog cell that is derived analytically rather than from a measured anchor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnalyticOnlyEntry {
    pub id: String,
    pub model_id: String,
    pub model_family: String,
    pub route: String,
    pub backend: AnchorBackend,
    pub tier: String,
    pub basis: AnalyticOnlyBasis,
    /// Human-readable statement of what is missing. Empty is refused: a classification with no
    /// stated reason is a gap wearing a row's clothes.
    pub reason: String,
    pub evidence: Option<AnalyticOnlyEvidence>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorBackend {
    Mlx,
    Candle,
}

impl AnchorBackend {
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Mlx => "mlx",
            Self::Candle => "candle",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorLoadShape {
    EagerMaterialization,
    DeferredMaterialization,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnchorSource {
    /// Repo-relative path of the retained evidence file; must be a compiled-in source.
    pub path: String,
    /// SHA-256 of that file's bytes at extraction time.
    pub sha256: String,
    /// The calibration record inside it this anchor was extracted from.
    pub record_id: String,
    /// The calibration campaign that produced the record. PROVENANCE, not currency: since sc-22511
    /// an anchor's currency is [`AnchorSource::loader_closure_digest`] and nothing else, so a new
    /// campaign fingerprint no longer demotes evidence whose loader never moved. It stays bound to
    /// the source record by `validate_anchor` so the anchor cannot misattribute its own origin.
    pub calibration_fingerprint: String,
    /// THE CURRENCY KEY (sc-22511, epic 22505 E9): the digest of the model's OWN loader closure —
    /// the source files that load and execute this model on this backend — at the revision the
    /// anchor was measured at. Derived by `scripts/anchor-loader-closure.mjs`, whose module comment
    /// owns the definition of the unit and what it deliberately does not see.
    ///
    /// The anchor is CURRENT while this still equals the digest declared for its
    /// `(model, backend lane)` in [`PACKAGED_ANCHOR_LOADER_CLOSURES`]. Because the unit contains no
    /// revision, no lock and no workspace input, a pin bump that leaves the loader's source
    /// untouched leaves this equal — which is exactly the claim E9 makes: an anchor predating an
    /// unrelated change stays authoritative.
    ///
    /// A RE-CAPTURE SIGNAL FOR THE PROBE TOOLING ONLY (sc-22738). `measure-memory-catalog.mjs`,
    /// `generate-memory-matrix.mjs` (`current` per anchor, `summary.staleAnchors`) and
    /// `stale-lane-report.mjs` compare this key to decide what to re-capture. Nothing in the
    /// runtime does: an anchor binds, derives and a bound refuses exactly as if this key matched,
    /// whether or not it does. There is no `is_current` on this type on purpose — a runtime
    /// function that could express "stale" is how a shared-engine fix that touches nearly every
    /// closure would silently move what a live request gets.
    pub loader_closure_digest: String,
    /// HOW the key above was derived (sc-22667). `None`: at the record's own measurement revision,
    /// the default. `Some`: at [`AnchorCurrencyAttestation::attested_revision`] instead, on the
    /// strength of a reviewed attestation in `config/anchor-currency-attestations.json` that the
    /// loader closure's diff from the measurement revision to that one is accounting-only or was
    /// witnessed unchanged by a re-measure on the same hardware. Copied into the store by
    /// `scripts/anchor-loader-closure.mjs --stamp-anchors`, never written here; carried so a
    /// current anchor cannot hide whether it is current by measurement or by attestation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub currency_attestation: Option<AnchorCurrencyAttestation>,
}

/// A reviewed statement that an anchor's evidence still describes the loader at a revision later
/// than its measurement (sc-22667, epic 22657). The repository's invalidation doctrine is
/// two-gated: a differing loader-closure digest says the SOURCE moved, and only a
/// load-or-device-path change with no behaviour witness says the MEMORY BEHAVIOUR did. This is the
/// second gate written down — `why` classifies every changed closure file, `witness` names the
/// re-measure (or states there is none and why the diff alone suffices). It is bounded: it names
/// one `attested_revision`, and a pin bump that moves the loader closure past it stales the anchor
/// again exactly as if the attestation were absent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnchorCurrencyAttestation {
    /// The inference revision the cited record was measured at — must equal the record's own.
    pub measured_revision: String,
    /// The inference revision the currency key was derived at instead.
    pub attested_revision: String,
    /// When the diff was read (ISO date).
    pub attested_at: String,
    /// The story that reviewed it.
    pub story: String,
    /// `accounting-only` (every changed file prices, reports or tests; none loads or executes) or
    /// `witnessed-unchanged` (load-path files changed, and a re-measure on the same hardware
    /// reproduced the anchor).
    pub class: String,
    /// The file-by-file reading of the diff.
    pub why: String,
    /// The behaviour witness, or the stated reason none was needed.
    pub witness: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnchorGeometry {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    /// Output rate, bound to the record's `outputFps` measurement. `None` where the record states
    /// none — every image capture, whose single frame has no rate — and the absence is checked in
    /// BOTH directions so a missing rate cannot be silently invented or dropped.
    pub fps: Option<u32>,
}

/// The measured per-phase ACTIVE peak decomposition of the anchor render.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnchorPhaseBytes {
    pub conditioning: u64,
    pub denoise: u64,
    pub decode: u64,
}

/// The bounded rungs the anchor render itself engaged, taken from the source record's
/// `strategy.engagedRungs`. A phase whose derivation reuses the anchor's measured intercept
/// requires the anchor to have run that phase UNBOUNDED; see
/// [`MemoryAnchor::derive_video_phase_peaks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnchorMeasuredRegime {
    /// `bounded_decode` was engaged for the anchor render.
    pub decode_tiled: bool,
    /// `bounded_transformer_residency` was engaged for the anchor render.
    pub transformer_windowed: bool,
    /// `staged_residency` was engaged for the anchor render. On the candle image lane this — not
    /// the record's `loadShape` — is the axis that decides whether the text encoder was still
    /// co-resident during conditioning, so it is load-bearing for
    /// [`MemoryAnchor::derive_image_phase_peaks`] rather than informational.
    pub staged: bool,
    /// `bounded_attention` was engaged for the anchor render.
    pub attention_chunked: bool,
}

/// Explicit two-anchor role of one [`MemoryAnchor`] row (`SW-7418` / `MMA-2`, `E1`).
///
/// Every packaged image and video row declares its role so no row can stand in for the other
/// anchor:
/// * `Resident` — measured peak with no memory optimization engaged (or staged for an
///   always-staging engine such as MLX `minimax_h3_image`).
/// * `Optimized` — measured peak with every equivalent measure the engine implements engaged at
///   once.
/// * `ResidentAndOptimized` — engine implements no equivalent measure, so one capture is both
///   anchors.
/// * `Interim` — Candle lane-default staged capture (or other partial capture), retained as a D5
///   interim derivation source and explicitly neither of the two anchors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorRole {
    Resident,
    Optimized,
    ResidentAndOptimized,
    Interim,
}

impl AnchorRole {
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Optimized => "optimized",
            Self::ResidentAndOptimized => "resident_and_optimized",
            Self::Interim => "interim",
        }
    }

    pub const fn is_resident(self) -> bool {
        matches!(self, Self::Resident | Self::ResidentAndOptimized)
    }

    pub const fn is_optimized(self) -> bool {
        matches!(self, Self::Optimized | Self::ResidentAndOptimized)
    }
}

/// One measured anchor: identity plus the peak decomposition of exactly one retained render.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MemoryAnchor {
    pub id: String,
    /// Canonical model-quant identity (`<modelId>:<backend>:<tier>[:<variant>:<decoder>]`,
    /// `SW-7418` / `MMA-2`). Written on every packaged image and video anchor row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_quant_id: Option<String>,
    pub model_id: String,
    /// Catalog family of `model_id`, carried for diagnostics and for the anchor-extraction receipt.
    ///
    /// NOT an identity conjunct and NOT authoritative: the source calibration record carries no
    /// family field, so this cannot be bound to the evidence the way every other identity axis is.
    /// The CATALOG (`models[].family` in the builtin manifest) is the authority, and the extractor
    /// populates this from it — an anchor lookup keys on `model_id` alone, which the record does
    /// bind. Never re-derive a guard from this field.
    pub model_family: String,
    /// Resolved engine id. The retained LTX-2.5 corpus carries no `target.route`, so this binds
    /// against `target.provider` exactly as `video_memory_curves::source_route` does.
    pub route: String,
    /// Provider descriptor id the anchor render was measured against. The measurement pins one
    /// artifact repository/revision, so a different provider answering for the same catalog model
    /// must not inherit it.
    pub provider: String,
    pub backend: AnchorBackend,
    /// Plan tier key: `q4` / `q8` / `bf16` / ...
    pub tier: String,
    /// LTX-2.5 pipeline identity — the same axes the fitted curves key on. The corpus has no
    /// dev-vs-distilled pair at a common regime, so a request on the other variant/decoder is not
    /// derivable from this anchor.
    ///
    /// `None` where the source record states no pipeline axes at all (sc-22510): every image
    /// capture, and the LTX-2.3 sweep. A `None` anchor answers no variant-keyed lookup — it is
    /// not a wildcard — because a record that never named a variant cannot certify one.
    pub transformer_variant: Option<Ltx25TransformerVariant>,
    pub decoder: Option<Ltx25Decoder>,
    /// SW-F363 / SW-7418: which regime slot of its cell this row occupies in `regimeAnchors`.
    /// `None` on every [`MemoryAnchorStore::anchors`] row and `Some` on every
    /// [`MemoryAnchorStore::regime_anchors`] row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regime: Option<AnchorRegime>,
    /// Explicit two-anchor role (`SW-7418` / `MMA-2`, `E1`), marking whether this row is the
    /// model quant's resident anchor, optimized anchor, both (no measures implemented), or a D5
    /// interim capture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_role: Option<AnchorRole>,
    /// Equivalent measures implemented by the engine for this model quant (`SW-7418` / `MMA-2`),
    /// used by D5 interim derivation so a model quant missing its optimized anchor derives only
    /// the measures its engine actually implements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub implemented_measures: Option<AnchorMeasuredRegime>,
    pub mode: String,
    /// The measured overlay. Dedicated identity routes include their identity network in the
    /// canonical model quant; optional adapters remain separate overlay evidence.
    pub overlay: Option<String>,
    pub reference_count: u32,
    /// Fixed identity network residency included in a qualified InstantID/PuLID capture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity_resident_bytes: Option<u64>,
    /// Materialization shape the anchor render ran under. This is LOAD-BEARING, not informational:
    /// a deferred-measured conditioning intercept does not price an eager request (the transformer
    /// residency is missing from it entirely), so the derivation refuses that combination.
    pub load_shape: AnchorLoadShape,
    /// The bounded rungs the anchor render itself engaged, for the same reason.
    pub measured_regime: AnchorMeasuredRegime,
    pub source: AnchorSource,
    pub geometry: AnchorGeometry,
    pub phase_active_peak_bytes: AnchorPhaseBytes,
    /// The measured per-phase ALLOCATOR levels of the anchor render (active + retained cache at
    /// each phase's peak), bound byte-exactly to the source record's
    /// `observedMemory.<phase>.allocatorBytes` in BOTH directions: a record that reports all
    /// three phase allocator levels must have them here, and an anchor may not invent them.
    /// This is the quantity the MLX image law derives ([`MemoryAnchor::derive_mlx_image_phase_peaks`])
    /// — see that section's comment for why actives cannot price that lane. `None` where the
    /// source record reports no complete per-phase allocator decomposition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_allocator_envelope_bytes: Option<AnchorPhaseBytes>,
    /// The measured overall allocator envelope of the anchor render (active + reclaimable).
    pub overall_allocator_envelope_bytes: u64,
    /// `Some` when this anchor VALIDATES its measured point but no FITTED lane law may derive from
    /// it, with the stated reason (epic 22505 feature-end fix round, per-model scoping). The reason
    /// is always a statement about fitting — a single measured geometry supports no per-pixel
    /// coefficient, an axis-free row keys no video variant — so the video law and the lane shims
    /// ([`MemoryAnchor::derive_image_phase_peaks`], [`MemoryAnchor::derive_mlx_image_phase_peaks`])
    /// refuse an anchor carrying it, and the memory matrix publishes the cell as
    /// `Anchored/underived`. The derivation law itself ([`MemoryAnchor::derive_phase_peaks`],
    /// sc-22663) fits nothing and does not consult it. Written by the extractor from the model's
    /// own retained evidence, never a blanket switch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub underived_reason: Option<String>,
    /// Resident byte sizes of the model quant's core components (`conditioning`, `transformer`,
    /// `decoder`) at the row's tier (`SW-7418` / `MMA-2`, `E1`). Populated on every packaged
    /// image and video anchor row so runtime derivation needs zero model-file reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component_bytes: Option<ComponentBytes>,
    /// Additional bytes for components loaded only by specific job modes beyond the anchor's base
    /// mode (e.g. `edit_image` VAE/vision encoder, `image_to_video` VAE encoder; `SW-7418` /
    /// `MMA-2`, `E2`). Added when deriving another mode of the same model quant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode_component_bytes: Option<BTreeMap<String, u64>>,
    /// Architecture facts of the model quant (`SW-7417`, `SW-7418`, `E1`), carried on every
    /// packaged image and video anchor row so admission scales geometry, partly optimized
    /// compositions, and cross-mode requests without reading model files on disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture_facts: Option<ArchitectureFacts>,
    /// The provider contract classifies `staged_residency` STRUCTURALLY NOT APPLICABLE on this
    /// anchor's lane (sc-22734), so the cell has no staged composition to be measured in.
    ///
    /// This is an architecture fact about the engine, not a property of the render: SenseNova-U1 is
    /// one fused dual-path checkpoint whose conditioning and denoise weights are interleaved in
    /// every resident layer, so there is no separable conditioning component to release and no
    /// phase boundary to stage at. The extractor writes it from the model's own manifest
    /// (`<lane>.memoryStrategyStructuralExemptions.staged_residency`, whose `evidence[].source`
    /// names the engine's `memory_strategy.rs`), never as a blanket switch.
    ///
    /// [`MemoryAnchor::derive_image_phase_peaks`] reads it to admit the ONE composition such a cell
    /// can be captured in. Its ordinary refusal of a resident candle anchor rests on the staged
    /// anchor being the SHALLOWER of two real compositions — a resident render additionally holds
    /// the text encoder through denoise and decode, which the staged intercepts do not price. Where
    /// staging is structurally impossible that asymmetry does not exist: resident IS the shallowest
    /// composition, there is no co-resident encoder above it, and the law prices it exactly as the
    /// MLX lane already prices its resident anchors.
    ///
    /// `#[serde(default)]` + `skip_serializing_if`: every packaged row predates this field, stays
    /// byte-identical, and keeps the old behaviour (`false` → the staged-only guard, unchanged).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub staged_residency_structurally_not_applicable: bool,
    /// SW-F363: this anchor's MLX provider stages EVERY request whatever rung is selected — the
    /// engine fact `enginesThatAlwaysStage.mlx` in `config/anchor-lane-default-strategy.json`,
    /// which the worker binds to the provider descriptor's `unconditionally_engages_staged_residency`.
    ///
    /// The MLX image law's mirror of [`Self::staged_residency_structurally_not_applicable`]: on such
    /// a lane the co-resident composition never executes, so the STAGED eager unbounded render is
    /// the widest composition the engine runs and is the lane's admissible anchor — and the
    /// resident one is not (it would claim a render the engine cannot produce).
    /// [`MemoryAnchor::derive_mlx_image_phase_peaks`] and
    /// [`MemoryAnchor::derive_mlx_image_activation_residues`] read it; nothing else does.
    ///
    /// `#[serde(default)]` + `skip_serializing_if`: emitted only when true, so every other packaged
    /// row is byte-identical and keeps the resident-only MLX law.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub staged_residency_unconditional: bool,
    /// The current registered route requires staging even when it is not a selectable measure.
    /// This is derived from the current native capability export, independently of the historical
    /// capture's measured regime and currency.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub staged_residency_required: bool,
}

/// Store-key spelling of the LTX-2.5 transformer variant, matching the retained evidence.
pub const fn transformer_variant_key(variant: Ltx25TransformerVariant) -> &'static str {
    match variant {
        Ltx25TransformerVariant::Distilled => "distilled",
        Ltx25TransformerVariant::Dev => "dev",
    }
}

/// Store-key spelling of the LTX-2.5 decoder, matching the retained evidence.
pub const fn decoder_key(decoder: Ltx25Decoder) -> &'static str {
    match decoder {
        Ltx25Decoder::Conv => "conv",
        Ltx25Decoder::DiffVae => "diffvae",
    }
}

/// Key spelling of an optional pipeline axis. A record that states no variant/decoder keys on
/// `"-"`, which no stated axis spells, so the two can never collide in the identity map.
fn optional_axis_key(value: Option<&str>) -> &str {
    value.unwrap_or("-")
}

fn variant_key_opt(variant: Option<Ltx25TransformerVariant>) -> &'static str {
    match variant {
        Some(variant) => transformer_variant_key(variant),
        None => "-",
    }
}

fn decoder_key_opt(decoder: Option<Ltx25Decoder>) -> &'static str {
    match decoder {
        Some(decoder) => decoder_key(decoder),
        None => "-",
    }
}

/// The `(model, tier, backend lane)` coverage cell — the unit the routing catalog enumerates and
/// the unit every cell must be classified in exactly once, as either an anchor or analytic-only.
fn coverage_cell(
    model_id: &str,
    tier: &str,
    backend: AnchorBackend,
) -> (String, String, AnchorBackend) {
    (model_id.to_owned(), tier.to_owned(), backend)
}

/// Strict parse plus the invariants serde cannot express. No partial store is usable.
pub fn load_memory_anchors(raw: &str) -> Result<MemoryAnchorStore, String> {
    let store: MemoryAnchorStore = serde_json::from_str(raw)
        .map_err(|error| format!("memory anchors do not parse: {error}"))?;
    if store.schema_version != MEMORY_ANCHOR_SCHEMA_VERSION {
        return Err(format!(
            "memory anchor schema version {} is not the supported {MEMORY_ANCHOR_SCHEMA_VERSION}",
            store.schema_version
        ));
    }
    let mut identities = BTreeMap::new();
    for anchor in &store.anchors {
        let identity = (
            anchor.model_id.clone(),
            anchor.tier.clone(),
            anchor.backend,
            variant_key_opt(anchor.transformer_variant),
            decoder_key_opt(anchor.decoder),
        );
        if let Some(previous) = identities.insert(identity, &anchor.id) {
            return Err(format!(
                "duplicate memory anchor for ({}, {}, {}, {}, {}): {} and {} — exactly one anchor \
                 per (model, tier, backend lane, transformer variant, decoder) is the schema \
                 invariant",
                anchor.model_id,
                anchor.tier,
                anchor.backend.as_key(),
                variant_key_opt(anchor.transformer_variant),
                decoder_key_opt(anchor.decoder),
                previous,
                anchor.id
            ));
        }
        if anchor.regime.is_some() {
            return Err(format!(
                "memory anchor {} names a regime; regime anchors belong in regimeAnchors, never \
                 among the cell's derivation anchors",
                anchor.id
            ));
        }
        validate_anchor(anchor)?;
    }
    let mut regime_identities = BTreeMap::new();
    for anchor in &store.regime_anchors {
        let Some(regime) = anchor.regime else {
            return Err(format!(
                "regime anchor {} names no regime; a cell's derivation anchor belongs in anchors",
                anchor.id
            ));
        };
        let identity = (
            anchor.model_id.clone(),
            anchor.tier.clone(),
            anchor.backend,
            variant_key_opt(anchor.transformer_variant),
            decoder_key_opt(anchor.decoder),
            regime,
        );
        if let Some(previous) = regime_identities.insert(identity, &anchor.id) {
            return Err(format!(
                "duplicate regime anchor for ({}, {}, {}, {}, {}, {}): {} and {} — exactly one \
                 anchor per regime of a (model, tier, backend lane, transformer variant, decoder)",
                anchor.model_id,
                anchor.tier,
                anchor.backend.as_key(),
                variant_key_opt(anchor.transformer_variant),
                decoder_key_opt(anchor.decoder),
                regime.as_key(),
                previous,
                anchor.id
            ));
        }
    }
    // Identity first, over the whole array, so a duplicate is named as one whatever its records say.
    for anchor in &store.regime_anchors {
        validate_anchor(anchor)?;
    }
    validate_analytic_only(&store)?;
    validate_component_deltas(&store)?;
    validate_exceeded_bounds(&store)?;
    validate_observed_operating_envelopes(&store)?;
    validate_training_anchors(&store)?;
    validate_audio_anchors(&store)?;
    Ok(store)
}

impl ObservedOperatingEnvelope {
    pub fn validate(&self) -> Result<(), String> {
        validate_accounting_context(
            &self.model_id,
            &self.recipe,
            &self.accounting,
            &self.operating_conditions,
        )
    }
}

pub(crate) fn validate_accounting_context(
    model_id: &str,
    recipe: &ObservedExecutionRecipe,
    accounting: &OwnedProcessAccountingEvidence,
    conditions: &ObservedOperatingConditions,
) -> Result<(), String> {
    accounting.validate()?;
    let identity = &accounting.identity;
    if !model_id.starts_with("flux3")
        || recipe.schema_version != 1
        || recipe.backend != AnchorBackend::Candle
        || !matches!(recipe.provider.as_str(), "flux3_klein" | "flux3_klein_base")
        || recipe.tier.trim().is_empty()
        || ![
            &recipe.actual_load_spec_sha256,
            &recipe.actual_generation_request_sha256,
            &recipe.invocation_request_sha256,
            &recipe.measured_strategy_sha256,
        ]
        .iter()
        .all(|hash| is_sha256(hash))
        || conditions.schema_version != 1
        || conditions.sharing_mode != "bounded-shared"
        || conditions.observation_scope != "producer-reservation-admission"
        || conditions.fit_authorization
        || conditions.exclusive_throughput_claim
        || conditions.physical_residency_claim
        || !accounting_timestamp_valid(&conditions.observed_at)
        || conditions.physical_gpu_id != identity.physical_gpu_id
        || conditions.gpu_uuid != identity.gpu_uuid
        || conditions.pci_bus_id != identity.pci_bus_id
        || conditions.total_device_bytes == 0
        || conditions.free_device_bytes == 0
        || conditions.free_device_bytes > conditions.total_device_bytes
        || conditions.foreign_dedicated_bytes >= conditions.total_device_bytes
        || conditions.foreign_process_limit_bytes != 1_073_741_824
        || conditions.foreign_total_limit_bytes != 3_221_225_472
        || conditions.foreign_dedicated_bytes > conditions.foreign_total_limit_bytes
        || conditions.foreign_max_process_bytes > conditions.foreign_process_limit_bytes
        || conditions.foreign_max_process_bytes > conditions.foreign_dedicated_bytes
        || (conditions.foreign_process_count == 0
            && (conditions.foreign_dedicated_bytes != 0
                || conditions.foreign_max_process_bytes != 0))
    {
        return Err("invalid observed recipe or admission-instant operating conditions".into());
    }
    Ok(())
}

impl MemoryAnchorStore {
    /// Exact executed-recipe observation only. This never authorizes fit, scales geometry, or
    /// enters a residency derivation. Hardware and contemporaneous conditions remain visible.
    pub fn observed_operating_envelopes_for<'a>(
        &'a self,
        model_id: &'a str,
        recipe: &'a ObservedExecutionRecipe,
    ) -> impl Iterator<Item = &'a ObservedOperatingEnvelope> + 'a {
        self.observed_operating_envelopes
            .iter()
            .filter(move |entry| entry.model_id == model_id && &entry.recipe == recipe)
    }
}

pub(crate) fn accounting_digest(domain: &str, value: &serde_json::Value) -> String {
    fn canonical(value: &serde_json::Value) -> serde_json::Value {
        match value {
            serde_json::Value::Object(map) => {
                let sorted: BTreeMap<_, _> = map
                    .iter()
                    .map(|(key, value)| (key.clone(), canonical(value)))
                    .collect();
                serde_json::Value::Object(sorted.into_iter().collect())
            }
            serde_json::Value::Array(array) => {
                serde_json::Value::Array(array.iter().map(canonical).collect())
            }
            _ => value.clone(),
        }
    }
    let mut hasher = Sha256::new();
    hasher.update(domain.as_bytes());
    hasher.update(serde_json::to_vec(&canonical(value)).expect("JSON values serialize"));
    format!("{:x}", hasher.finalize())
}

fn validate_observed_operating_envelopes(store: &MemoryAnchorStore) -> Result<(), String> {
    let mut seen = std::collections::BTreeSet::new();
    for entry in &store.observed_operating_envelopes {
        entry.validate()?;
        if !seen.insert(&entry.id) {
            return Err(format!("duplicate accounting observation {}", entry.id));
        }
        let (_, raw) = PACKAGED_MEMORY_ANCHOR_SOURCES
            .iter()
            .find(|(path, _)| *path == entry.source.path)
            .ok_or_else(|| {
                format!(
                    "accounting observation {} cites an unpackaged source",
                    entry.id
                )
            })?;
        if format!("{:x}", Sha256::digest(raw.as_bytes())) != entry.source.sha256 {
            return Err(format!(
                "accounting observation {} source digest mismatch",
                entry.id
            ));
        }
        let corpus: serde_json::Value =
            serde_json::from_str(raw).map_err(|error| error.to_string())?;
        let records = corpus
            .get("records")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| "accounting observation source has no records".to_string())?;
        let matches: Vec<_> = records
            .iter()
            .filter(|record| {
                record.get("id").and_then(serde_json::Value::as_str)
                    == Some(entry.source.record_id.as_str())
            })
            .collect();
        if matches.len() != 1 {
            return Err("accounting observation source record is missing or ambiguous".into());
        }
        let record = matches[0];
        if record
            .get("measurementKind")
            .and_then(serde_json::Value::as_str)
            != Some("windows-owned-process-accounting-v1")
            || record.get("backend").and_then(serde_json::Value::as_str) != Some("candle")
            || record
                .get("evidenceScope")
                .and_then(serde_json::Value::as_str)
                != Some("authoritative")
            || !matches!(
                record.get("status").and_then(serde_json::Value::as_str),
                Some("complete" | "runtime_complete")
            )
            || record.get("observedMemory").is_some()
            || record
                .pointer("/target/modelId")
                .and_then(serde_json::Value::as_str)
                != Some(entry.model_id.as_str())
            || record
                .pointer("/target/provider")
                .and_then(serde_json::Value::as_str)
                != Some(entry.recipe.provider.as_str())
            || record
                .pointer("/target/tier")
                .and_then(serde_json::Value::as_str)
                != Some(entry.recipe.tier.as_str())
        {
            return Err("accounting observation source identity/kind disagrees".into());
        }
        let read = |key: &str| {
            record
                .get(key)
                .cloned()
                .ok_or_else(|| format!("accounting record lacks {key}"))
        };
        let accounting: OwnedProcessAccountingEvidence =
            serde_json::from_value(read("ownedProcessMemory")?)
                .map_err(|error| error.to_string())?;
        let recipe: ObservedExecutionRecipe =
            serde_json::from_value(read("observedExecutionRecipe")?)
                .map_err(|error| error.to_string())?;
        let conditions: ObservedOperatingConditions =
            serde_json::from_value(read("observedOperatingConditions")?)
                .map_err(|error| error.to_string())?;
        if record
            .get("observedExecutionRecipeSha256")
            .and_then(serde_json::Value::as_str)
            != Some(
                accounting_digest(
                    "flux3_observed_execution_recipe_v1\0",
                    &read("observedExecutionRecipe")?,
                )
                .as_str(),
            )
            || recipe.measured_strategy_sha256
                != accounting_digest("flux3_observed_memory_strategy_v1\0", &read("strategy")?)
        {
            return Err("accounting observation execution recipe/strategy binding changed".into());
        }
        if record
            .pointer("/diagnostics/measurements")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|measurements| {
                measurements.iter().any(|measurement| {
                    measurement
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|name| name.ends_with("DevicePeakDelta"))
                })
            })
        {
            return Err("accounting observation aliases legacy device deltas".into());
        }
        if accounting != entry.accounting
            || recipe != entry.recipe
            || conditions != entry.operating_conditions
        {
            return Err("accounting observation drifted from retained typed evidence".into());
        }
    }
    Ok(())
}

/// An attestation is a justification or it is nothing (sc-22667): both revisions must be real
/// and distinct, and the reading of the diff must be stated. What is NOT checked here is whether
/// the attested revision equals the pin — that is the currency verdict, reported by the probe
/// tooling and never a load failure, exactly as a mismatched digest is. One check for both row
/// kinds that carry an [`AnchorSource`]: an anchor and a measured lower bound are stamped by the
/// same walk (`anchor-loader-closure.mjs --stamp-anchors`) and attested from the same file.
fn validate_currency_attestation(
    kind: &str,
    id: &str,
    source: &AnchorSource,
) -> Result<(), String> {
    let Some(attestation) = &source.currency_attestation else {
        return Ok(());
    };
    for (field, revision) in [
        ("measuredRevision", &attestation.measured_revision),
        ("attestedRevision", &attestation.attested_revision),
    ] {
        if !is_revision(revision) {
            return Err(format!(
                "{kind} {id} currency attestation {field} {revision:?} is not a 40-hex revision"
            ));
        }
    }
    if attestation.measured_revision == attestation.attested_revision {
        return Err(format!(
            "{kind} {id} currency attestation attests its own measurement revision {}",
            attestation.measured_revision
        ));
    }
    for (field, value) in [
        ("attestedAt", &attestation.attested_at),
        ("story", &attestation.story),
        ("class", &attestation.class),
        ("why", &attestation.why),
        ("witness", &attestation.witness),
    ] {
        if value.trim().is_empty() {
            return Err(format!(
                "{kind} {id} currency attestation states no {field} — an attestation without its \
                 justification is a re-stamp"
            ));
        }
    }
    Ok(())
}

/// The exceeded-bound half of the store's invariants (sc-22738).
///
/// The handshake is the anchor's, narrowed to the fields the inequality is made of: the cited
/// corpus must be compiled in, hash to what the row recorded, and carry an `exceededBounds` entry
/// whose identity, geometry and byte figures are the row's. The store may not drift from the
/// retained evidence it cites, and a bound is the one row kind where drift would turn a refusal on.
fn validate_exceeded_bounds(store: &MemoryAnchorStore) -> Result<(), String> {
    let mut seen = BTreeMap::new();
    for bound in &store.exceeded_bounds {
        if let Some(previous) = seen.insert(bound.id.clone(), &bound.id) {
            return Err(format!("duplicate exceeded bound {previous}"));
        }
        validate_currency_attestation("exceeded bound", &bound.id, &bound.source)?;
        if bound.geometry.width == 0 || bound.geometry.height == 0 || bound.geometry.frames == 0 {
            return Err(format!(
                "exceeded bound {} has a degenerate geometry",
                bound.id
            ));
        }
        if bound.reason.trim().is_empty() {
            return Err(format!(
                "exceeded bound {} states no hard-stop reason — an unexplained refusal is a gap \
                 wearing a row's clothes",
                bound.id
            ));
        }
        // The guard samples and terminates at or above its ceiling, so a row claiming a footprint
        // BELOW the ceiling it cites did not come from a hard stop at all.
        if bound.ceiling_bytes == 0 || bound.observed_footprint_bytes < bound.ceiling_bytes {
            return Err(format!(
                "exceeded bound {} records footprint {} under its own hard-stop ceiling {} — that \
                 is not a run the guard stopped",
                bound.id, bound.observed_footprint_bytes, bound.ceiling_bytes
            ));
        }
        if bound.host_memory_bytes < bound.observed_footprint_bytes {
            return Err(format!(
                "exceeded bound {} records a footprint larger than the whole capture host",
                bound.id
            ));
        }
        if !is_sha256(&bound.source.loader_closure_digest) {
            return Err(format!(
                "exceeded bound {} loader closure digest {} is not a sha256",
                bound.id, bound.source.loader_closure_digest
            ));
        }
        let Some((_, source_raw)) = PACKAGED_MEMORY_ANCHOR_SOURCES
            .iter()
            .find(|(path, _)| *path == bound.source.path)
        else {
            return Err(format!(
                "exceeded bound {} cites source {} which is not a compiled retained-evidence file",
                bound.id, bound.source.path
            ));
        };
        let digest = format!("{:x}", Sha256::digest(source_raw.as_bytes()));
        if digest != bound.source.sha256 {
            return Err(format!(
                "exceeded bound {} source digest mismatch for {}: recorded {} actual {digest}",
                bound.id, bound.source.path, bound.source.sha256
            ));
        }
        let source: serde_json::Value = serde_json::from_str(source_raw).map_err(|error| {
            format!(
                "retained evidence {} does not parse: {error}",
                bound.source.path
            )
        })?;
        let entry = source
            .get("exceededBounds")
            .and_then(|entries| entries.as_array())
            .and_then(|entries| {
                entries.iter().find(|entry| {
                    entry.get("id").and_then(|id| id.as_str())
                        == Some(bound.source.record_id.as_str())
                })
            })
            .ok_or_else(|| {
                format!(
                    "exceeded bound {} cites entry {} absent from the exceededBounds of {}",
                    bound.id, bound.source.record_id, bound.source.path
                )
            })?;
        let target = entry.get("target").unwrap_or(&serde_json::Value::Null);
        let str_at = |value: &serde_json::Value, key: &str| {
            value
                .get(key)
                .and_then(|value| value.as_str())
                .map(str::to_owned)
        };
        let u64_at = |value: &serde_json::Value, key: &str| value.get(key).and_then(|v| v.as_u64());
        let entry_route = str_at(target, "route").or_else(|| str_at(target, "provider"));
        let load_shape_key = match bound.load_shape {
            AnchorLoadShape::EagerMaterialization => "eager_materialization",
            AnchorLoadShape::DeferredMaterialization => "deferred_materialization",
        };
        let geometry = target.get("geometry").unwrap_or(&serde_json::Value::Null);
        let entry_overlay = str_at(target, "overlay")
            .filter(|overlay| overlay != "none")
            .filter(|overlay| !overlay.is_empty());
        if str_at(target, "modelId").as_deref() != Some(bound.model_id.as_str())
            || str_at(target, "tier").as_deref() != Some(bound.tier.as_str())
            || str_at(entry, "backend").as_deref() != Some(bound.backend.as_key())
            || str_at(target, "mode").as_deref() != Some(bound.mode.as_str())
            || str_at(target, "provider").as_deref() != Some(bound.provider.as_str())
            || entry_route.as_deref() != Some(bound.route.as_str())
            || optional_axis_key(str_at(target, "transformerVariant").as_deref())
                != variant_key_opt(bound.transformer_variant)
            || optional_axis_key(str_at(target, "decoder").as_deref())
                != decoder_key_opt(bound.decoder)
            || str_at(entry, "loadShape").as_deref() != Some(load_shape_key)
            || str_at(entry, "calibrationFingerprint").as_deref()
                != Some(bound.source.calibration_fingerprint.as_str())
            || entry_overlay != bound.overlay
            || str_at(target, "anchorRegime").as_deref() != bound.regime.map(AnchorRegime::as_key)
            || u64_at(entry, "referenceCount") != Some(u64::from(bound.reference_count))
        {
            return Err(format!(
                "exceeded bound {} identity disagrees with its source entry {}",
                bound.id, bound.source.record_id
            ));
        }
        if u64_at(geometry, "width") != Some(u64::from(bound.geometry.width))
            || u64_at(geometry, "height") != Some(u64::from(bound.geometry.height))
            || u64_at(geometry, "frames") != Some(u64::from(bound.geometry.frames))
            || u64_at(entry, "observedFootprintBytes") != Some(bound.observed_footprint_bytes)
            || u64_at(entry, "ceilingBytes") != Some(bound.ceiling_bytes)
            || entry
                .get("hardware")
                .and_then(|hardware| u64_at(hardware, "memoryBytes"))
                != Some(bound.host_memory_bytes)
            || str_at(entry, "reason").as_deref() != Some(bound.reason.as_str())
        {
            return Err(format!(
                "exceeded bound {} figures disagree with its source entry {} — the store may not \
                 drift from the retained evidence it cites",
                bound.id, bound.source.record_id
            ));
        }
    }
    Ok(())
}

/// The analytic-only half of the store's invariants (sc-22510).
///
/// A cell is classified exactly once. An anchored cell may not ALSO be declared analytic-only —
/// that would let a measured cell be quietly demoted to an architecture estimate while the anchor
/// sat unused — and two analytic rows for one cell would let a reader draw either conclusion.
fn validate_analytic_only(store: &MemoryAnchorStore) -> Result<(), String> {
    let anchored: std::collections::BTreeSet<_> = store
        .anchors
        .iter()
        .map(|anchor| coverage_cell(&anchor.model_id, &anchor.tier, anchor.backend))
        .collect();
    let mut seen = BTreeMap::new();
    for entry in &store.analytic_only {
        if entry.reason.trim().is_empty() {
            return Err(format!(
                "analytic-only entry {} states no reason — an unexplained classification is a gap",
                entry.id
            ));
        }
        let cell = coverage_cell(&entry.model_id, &entry.tier, entry.backend);
        if anchored.contains(&cell) {
            return Err(format!(
                "analytic-only entry {} names ({}, {}, {}), which carries a measured anchor — a \
                 cell is classified exactly once",
                entry.id,
                entry.model_id,
                entry.tier,
                entry.backend.as_key()
            ));
        }
        if let Some(previous) = seen.insert(cell, &entry.id) {
            return Err(format!(
                "duplicate analytic-only entry for ({}, {}, {}): {} and {}",
                entry.model_id,
                entry.tier,
                entry.backend.as_key(),
                previous,
                entry.id
            ));
        }
        match (entry.basis, entry.evidence.as_ref()) {
            (AnalyticOnlyBasis::NoRetainedEvidence, Some(_)) => {
                return Err(format!(
                    "analytic-only entry {} claims no retained evidence yet cites some",
                    entry.id
                ));
            }
            (AnalyticOnlyBasis::NoRetainedEvidence, None) => {}
            (_, None) => {
                return Err(format!(
                    "analytic-only entry {} names an evidence basis but cites no evidence",
                    entry.id
                ));
            }
            (_, Some(evidence)) => validate_analytic_evidence(&entry.id, evidence)?,
        }
    }
    Ok(())
}

fn validate_analytic_evidence(id: &str, evidence: &AnalyticOnlyEvidence) -> Result<(), String> {
    if evidence.sha256.len() != 64 || !evidence.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!(
            "analytic-only entry {id} cites a malformed source digest"
        ));
    }
    if evidence.repo.is_some() && evidence.revision.is_none() {
        return Err(format!(
            "analytic-only entry {id} cites a foreign repository without the revision it was read \
             at — a citation that floats with someone else's default branch proves nothing"
        ));
    }
    // A repo-local citation of a file that happens to be compiled in gets the same byte-exact
    // handshake the anchors get; one that is not compiled in carries provenance only, which is all
    // an analytic-only row is asked for (it feeds no derivation).
    if evidence.repo.is_none() {
        let path = evidence
            .path
            .split_once('#')
            .map_or(evidence.path.as_str(), |(file, _)| file);
        if let Some((_, raw)) = PACKAGED_MEMORY_ANCHOR_SOURCES
            .iter()
            .find(|(candidate, _)| *candidate == path)
        {
            let digest = format!("{:x}", Sha256::digest(raw.as_bytes()));
            if digest != evidence.sha256 {
                return Err(format!(
                    "analytic-only entry {id} source digest mismatch for {path}: recorded {} \
                     actual {digest}",
                    evidence.sha256
                ));
            }
        }
    }
    Ok(())
}

/// One anchor's extraction handshake against the compiled-in retained evidence.
fn validate_anchor(anchor: &MemoryAnchor) -> Result<(), String> {
    validate_anchor_with_sources(anchor, PACKAGED_MEMORY_ANCHOR_SOURCES)
}

fn validate_anchor_with_sources(
    anchor: &MemoryAnchor,
    sources: &[(&str, &str)],
) -> Result<(), String> {
    if anchor.geometry.width == 0 || anchor.geometry.height == 0 || anchor.geometry.frames == 0 {
        return Err(format!(
            "memory anchor {} has a degenerate geometry",
            anchor.id
        ));
    }
    if anchor.phase_active_peak_bytes.conditioning == 0
        || anchor.phase_active_peak_bytes.denoise == 0
        || anchor.phase_active_peak_bytes.decode == 0
        || anchor.overall_allocator_envelope_bytes == 0
    {
        return Err(format!("memory anchor {} has a zero phase peak", anchor.id));
    }
    // Shape only. A MISMATCHED loader digest is a staleness verdict at admission, never a load
    // failure: the store keeps carrying the evidence it measured, and the derivation declines to
    // price with it until the digest agrees again.
    if !is_sha256(&anchor.source.loader_closure_digest) {
        return Err(format!(
            "memory anchor {} loader closure digest {} is not a sha256",
            anchor.id, anchor.source.loader_closure_digest
        ));
    }
    validate_currency_attestation("memory anchor", &anchor.id, &anchor.source)?;
    // SW-F363: an always-staging engine is an MLX descriptor fact, and such an engine cannot have
    // produced an unstaged render.
    if anchor.staged_residency_unconditional
        && (anchor.backend != AnchorBackend::Mlx || !anchor.measured_regime.staged)
    {
        return Err(format!(
            "memory anchor {} claims an always-staging engine but is not a staged MLX render",
            anchor.id
        ));
    }
    let Some((_, source_raw)) = sources.iter().find(|(path, _)| *path == anchor.source.path) else {
        return Err(format!(
            "memory anchor {} cites source {} which is not a compiled retained-evidence file",
            anchor.id, anchor.source.path
        ));
    };
    let digest = format!("{:x}", Sha256::digest(source_raw.as_bytes()));
    if digest != anchor.source.sha256 {
        return Err(format!(
            "memory anchor {} source digest mismatch for {}: recorded {} actual {digest}",
            anchor.id, anchor.source.path, anchor.source.sha256
        ));
    }
    let source: serde_json::Value = serde_json::from_str(source_raw).map_err(|error| {
        format!(
            "retained evidence {} does not parse: {error}",
            anchor.source.path
        )
    })?;
    let records = source
        .get("records")
        .and_then(|records| records.as_array())
        .ok_or_else(|| format!("retained evidence {} has no records", anchor.source.path))?;
    let record = records
        .iter()
        .find(|record| {
            record.get("id").and_then(|id| id.as_str()) == Some(anchor.source.record_id.as_str())
        })
        .ok_or_else(|| {
            format!(
                "memory anchor {} cites record {} absent from {}",
                anchor.id, anchor.source.record_id, anchor.source.path
            )
        })?;
    if record.get("measurementKind").is_some() || record.get("ownedProcessMemory").is_some() {
        return Err("sampled accounting cannot satisfy a legacy residency/allocator anchor".into());
    }
    let target = record.get("target").unwrap_or(&serde_json::Value::Null);
    let str_at = |value: &serde_json::Value, key: &str| {
        value
            .get(key)
            .and_then(|value| value.as_str())
            .map(str::to_owned)
    };
    // `target.route` is absent from the LTX-2.5 seed; `video_memory_curves::source_route` treats
    // `target.provider` as the route spelling in exactly that case, and so does this.
    let record_route = str_at(target, "route").or_else(|| str_at(target, "provider"));
    if str_at(target, "modelId").as_deref() != Some(anchor.model_id.as_str())
        || str_at(target, "tier").as_deref() != Some(anchor.tier.as_str())
        || str_at(record, "backend").as_deref() != Some(anchor.backend.as_key())
        || str_at(target, "mode").as_deref() != Some(anchor.mode.as_str())
        || str_at(target, "provider").as_deref() != Some(anchor.provider.as_str())
        || record_route.as_deref() != Some(anchor.route.as_str())
        // Both directions: a record that states a pipeline axis must have it recorded, and one
        // that states none must not acquire one in the store (sc-22510).
        || optional_axis_key(str_at(target, "transformerVariant").as_deref())
            != variant_key_opt(anchor.transformer_variant)
        || optional_axis_key(str_at(target, "decoder").as_deref())
            != decoder_key_opt(anchor.decoder)
        || str_at(record, "calibrationFingerprint").as_deref()
            != Some(anchor.source.calibration_fingerprint.as_str())
    {
        return Err(format!(
            "memory anchor {} identity disagrees with its source record {}",
            anchor.id, anchor.source.record_id
        ));
    }
    // SW-F363 / SW-7418: when the source record explicitly carries `target.anchorRegime`, bind it
    // in both directions. When the source record predates `target.anchorRegime` (a promoted
    // historical resident or fully optimized capture under E1), `store.anchors` rows keep
    // `regime = None` while promoted `store.regime_anchors` rows may carry `Some(Resident)` or
    // `Some(Optimized)` provided their measured regime is consistent with the promoted slot.
    let record_regime = str_at(target, "anchorRegime");
    if let Some(ref rec_regime) = record_regime {
        if anchor.regime.map(AnchorRegime::as_key) != Some(rec_regime.as_str()) {
            return Err(format!(
                "memory anchor {} identity disagrees with its source record {}",
                anchor.id, anchor.source.record_id
            ));
        }
        // A second resident size is a resident render: no bounded rung may have run.
        if anchor.regime == Some(AnchorRegime::ResidentLarge)
            && (anchor.measured_regime.decode_tiled
                || anchor.measured_regime.attention_chunked
                || anchor.measured_regime.transformer_windowed)
        {
            return Err(format!(
                "memory anchor {} is a resident_large anchor measured under a bounded rung",
                anchor.id
            ));
        }
    } else if let Some(promoted_regime) = anchor.regime {
        if !anchor.id.starts_with("regime:") {
            return Err(format!(
                "memory anchor {} identity disagrees with its source record {}",
                anchor.id, anchor.source.record_id
            ));
        }
        match promoted_regime {
            AnchorRegime::Resident => {
                let valid_resident = !anchor.measured_regime.decode_tiled
                    && !anchor.measured_regime.attention_chunked
                    && !anchor.measured_regime.transformer_windowed
                    && (!anchor.measured_regime.staged
                        || anchor.staged_residency_unconditional
                        || anchor.staged_residency_structurally_not_applicable);
                if !valid_resident {
                    return Err(format!(
                        "memory anchor {} identity disagrees with its source record {}",
                        anchor.id, anchor.source.record_id
                    ));
                }
            }
            AnchorRegime::Optimized => {
                let any_engaged = anchor.measured_regime.staged
                    || anchor.measured_regime.decode_tiled
                    || anchor.measured_regime.attention_chunked
                    || anchor.measured_regime.transformer_windowed;
                if !any_engaged {
                    return Err(format!(
                        "memory anchor {} identity disagrees with its source record {}",
                        anchor.id, anchor.source.record_id
                    ));
                }
            }
            // Never promoted: an overlay witness and a second resident size are only ever explicit
            // `target.anchorRegime` captures.
            AnchorRegime::Lora | AnchorRegime::ResidentLarge => {
                return Err(format!(
                    "memory anchor {} identity disagrees with its source record {}",
                    anchor.id, anchor.source.record_id
                ));
            }
        }
    }
    if let Some(ref quant_id) = anchor.model_quant_id {
        let expected = anchor.canonical_model_quant_id();
        if quant_id != &expected {
            return Err(format!(
                "memory anchor {} modelQuantId {quant_id} disagrees with canonical identity {expected}",
                anchor.id
            ));
        }
    }
    if let Some(role) = anchor.anchor_role {
        if role.is_resident() {
            let valid_resident = !anchor.measured_regime.decode_tiled
                && !anchor.measured_regime.attention_chunked
                && !anchor.measured_regime.transformer_windowed
                && (!anchor.measured_regime.staged
                    || anchor.staged_residency_unconditional
                    || anchor.staged_residency_structurally_not_applicable);
            if !valid_resident {
                return Err(format!(
                    "memory anchor {} declares role {} but measured regime {:?} is not resident",
                    anchor.id,
                    role.as_key(),
                    anchor.measured_regime
                ));
            }
        }
    }
    if let Some(ref mode_components) = anchor.mode_component_bytes {
        for (mode_key, &bytes) in mode_components {
            if mode_key.trim().is_empty() || bytes == 0 {
                return Err(format!(
                    "memory anchor {} declares invalid modeComponentBytes entry ({mode_key:?}: {bytes})",
                    anchor.id
                ));
            }
        }
    }
    let load_shape_key = match anchor.load_shape {
        AnchorLoadShape::EagerMaterialization => "eager_materialization",
        AnchorLoadShape::DeferredMaterialization => "deferred_materialization",
    };
    if str_at(record, "loadShape").as_deref() != Some(load_shape_key) {
        return Err(format!(
            "memory anchor {} load shape disagrees with its source record {}",
            anchor.id, anchor.source.record_id
        ));
    }
    let engaged: Vec<&str> = record
        .get("strategy")
        .and_then(|strategy| strategy.get("engagedRungs"))
        .and_then(|rungs| rungs.as_array())
        .map(|rungs| rungs.iter().filter_map(|rung| rung.as_str()).collect())
        .unwrap_or_default();
    if anchor.measured_regime.decode_tiled != engaged.contains(&"bounded_decode")
        || anchor.measured_regime.transformer_windowed
            != engaged.contains(&"bounded_transformer_residency")
        || anchor.measured_regime.staged != engaged.contains(&"staged_residency")
        || anchor.measured_regime.attention_chunked != engaged.contains(&"bounded_attention")
    {
        return Err(format!(
            "memory anchor {} measured regime disagrees with the engaged rungs of its source \
             record {}",
            anchor.id, anchor.source.record_id
        ));
    }
    let geometry = target.get("geometry").unwrap_or(&serde_json::Value::Null);
    let u64_at = |value: &serde_json::Value, key: &str| value.get(key).and_then(|v| v.as_u64());
    if u64_at(geometry, "width") != Some(u64::from(anchor.geometry.width))
        || u64_at(geometry, "height") != Some(u64::from(anchor.geometry.height))
        || u64_at(geometry, "frames") != Some(u64::from(anchor.geometry.frames))
    {
        return Err(format!(
            "memory anchor {} geometry disagrees with its source record {}",
            anchor.id, anchor.source.record_id
        ));
    }
    // Overlay and reference shape are identity conjuncts of both anchor lookups (`krea_store_anchor`
    // and `candle_image_anchor` refuse an overlaid or reference-bearing anchor), so they are bound
    // to the record rather than stored and trusted. The corpora spell "no overlay" as the string
    // `"none"`. Older adapter records carry the actual reference count in their diagnostic
    // measurements rather than in target.referenceCount.
    let record_overlay = str_at(target, "overlay")
        .filter(|overlay| overlay != "none")
        .filter(|overlay| !overlay.is_empty());
    let record_reference_count = target
        .get("referenceCount")
        .and_then(serde_json::Value::as_u64)
        .or_else(|| {
            let measurements = record.pointer("/diagnostics/measurements")?.as_array()?;
            ["referenceImages", "referenceCount"]
                .iter()
                .find_map(|name| {
                    measurements.iter().find_map(|measurement| {
                        (measurement.get("name")?.as_str()? == *name)
                            .then(|| measurement.get("value")?.as_u64())
                            .flatten()
                    })
                })
        })
        .unwrap_or(0);
    if record_overlay != anchor.overlay
        || record_reference_count != u64::from(anchor.reference_count)
    {
        return Err(format!(
            "memory anchor {} overlay/reference shape disagrees with its source record {}",
            anchor.id, anchor.source.record_id
        ));
    }
    if anchor.overlay.as_deref() == Some("identity") || anchor.identity_resident_bytes.is_some() {
        let receipt: crate::memory_calibration::EvidenceRecord =
            serde_json::from_value(record.clone()).map_err(|error| error.to_string())?;
        let fixed = crate::memory_calibration::identity_runtime_resident_bytes(&receipt);
        if fixed.is_none() || fixed != anchor.identity_resident_bytes {
            return Err(format!(
                "memory anchor {} lacks matching qualified identity residency evidence",
                anchor.id
            ));
        }
    }
    let mut measured = BTreeMap::new();
    if let Some(measurements) = record
        .get("diagnostics")
        .and_then(|diagnostics| diagnostics.get("measurements"))
        .and_then(|measurements| measurements.as_array())
    {
        for entry in measurements {
            if let (Some(name), Some(value)) = (
                entry.get("name").and_then(|name| name.as_str()),
                entry.get("value").and_then(|value| value.as_u64()),
            ) {
                measured.insert(name.to_owned(), value);
            }
        }
    }
    let envelope = record
        .get("observedMemory")
        .and_then(|memory| memory.get("overall"))
        .and_then(|overall| overall.get("allocatorBytes"))
        .and_then(|bytes| bytes.as_u64());
    // Output rate is evidence identity, not decoration: bind it to the measured `outputFps` rather
    // than leaving a serialized field nothing checks. A still-image lane record carries no
    // `outputFps`, and the anchor must then carry no fps — absence has to agree in both directions
    // or a video anchor could quietly drop the field.
    if measured.get("outputFps").copied() != anchor.geometry.fps.map(u64::from) {
        return Err(format!(
            "memory anchor {} fps {:?} disagrees with the outputFps measurement of its source \
             record {}",
            anchor.id, anchor.geometry.fps, anchor.source.record_id
        ));
    }
    // The two lanes name the same three phase peaks differently: the MLX adapter reports unified
    // ACTIVE peaks, the candle adapter reports discrete-device peak DELTAS. The names are chosen by
    // the anchor's backend rather than by probing for whichever is present, so a record captured on
    // one lane cannot satisfy an anchor declared on the other.
    let (conditioning_key, denoise_key, decode_key) = match anchor.backend {
        AnchorBackend::Mlx => (
            "conditioningActivePeak",
            "denoiseActivePeak",
            "decodeActivePeak",
        ),
        AnchorBackend::Candle => (
            "conditioningDevicePeakDelta",
            "denoiseDevicePeakDelta",
            "decodeDevicePeakDelta",
        ),
    };
    if measured.get(conditioning_key).copied() != Some(anchor.phase_active_peak_bytes.conditioning)
        || measured.get(denoise_key).copied() != Some(anchor.phase_active_peak_bytes.denoise)
        || measured.get(decode_key).copied() != Some(anchor.phase_active_peak_bytes.decode)
        || envelope != Some(anchor.overall_allocator_envelope_bytes)
    {
        return Err(format!(
            "memory anchor {} peak bytes disagree with its source record {} — the store may not \
             drift from the retained evidence it cites",
            anchor.id, anchor.source.record_id
        ));
    }
    // Per-phase ALLOCATOR levels (epic 22505 feature-end fix round): bound in BOTH directions to
    // `observedMemory.<phase>.allocatorBytes`, so a record that reports the decomposition must
    // carry it and an anchor cannot invent or doctor one. The MLX image law derives from these.
    let phase_allocator = |phase: &str| {
        record
            .get("observedMemory")
            .and_then(|memory| memory.get(phase))
            .and_then(|entry| entry.get("allocatorBytes"))
            .and_then(serde_json::Value::as_u64)
            .filter(|&bytes| bytes > 0)
    };
    let record_allocators = match (
        phase_allocator("conditioning"),
        phase_allocator("denoise"),
        phase_allocator("decode"),
    ) {
        (Some(conditioning), Some(denoise), Some(decode)) => Some(AnchorPhaseBytes {
            conditioning,
            denoise,
            decode,
        }),
        _ => None,
    };
    if record_allocators != anchor.phase_allocator_envelope_bytes {
        return Err(format!(
            "memory anchor {} phase allocator envelopes disagree with the observedMemory of its \
             source record {} — the field is bound in both directions",
            anchor.id, anchor.source.record_id
        ));
    }
    if anchor
        .underived_reason
        .as_ref()
        .is_some_and(|reason| reason.trim().is_empty())
    {
        return Err(format!(
            "memory anchor {} declares itself underived without a reason — an unexplained \
             refusal is a gap wearing a field's clothes",
            anchor.id
        ));
    }
    // Component bytes are optional, but a stated set must state something: all-zero components
    // would make every phase's residue the whole measured peak and re-add nothing, i.e. a row that
    // silently prices every regime as the anchor's own.
    if anchor
        .component_bytes
        .is_some_and(|components| components.total() == 0)
    {
        return Err(format!(
            "memory anchor {} states component bytes that sum to zero",
            anchor.id
        ));
    }
    if let Some(facts) = anchor.architecture_facts {
        let zero_axis = facts.attention_heads == Some(0)
            || facts.head_dim == Some(0)
            || facts.transformer_blocks == Some(0)
            || facts.patch_size == Some(0)
            || facts.latent_channels == Some(0)
            || facts.vae_spatial_scale == Some(0)
            || facts.vae_temporal_scale == Some(0)
            || facts.activation_dtype_width == Some(0);
        if zero_axis {
            return Err(format!(
                "memory anchor {} states a zero architecture fact axis",
                anchor.id
            ));
        }
    }
    Ok(())
}

/// The component-delta half of the store's invariants (epic 22505 E2, feature-end fix round).
///
/// Every delta's byte value is RECOMPUTED from the compiled-in weights file inventory it cites, so
/// the store cannot carry a delta the shipped inventory does not entail — a zeroed, inflated or
/// re-pointed row fails the load rather than silently re-pricing a cell.
fn validate_component_deltas(store: &MemoryAnchorStore) -> Result<(), String> {
    let mut seen = BTreeMap::new();
    for delta in &store.component_deltas {
        let key = (
            delta.model_id.clone(),
            delta.backend,
            delta.tier.clone(),
            delta.axis,
            delta.to.clone(),
        );
        if let Some(previous) = seen.insert(key, &delta.id) {
            return Err(format!(
                "duplicate component delta for ({}, {}, {}, {:?}, {}): {} and {}",
                delta.model_id,
                delta.backend.as_key(),
                delta.tier,
                delta.axis,
                delta.to,
                previous,
                delta.id
            ));
        }
        // A row that names no files is the ZERO delta: the target crosses no component the sibling
        // lacks. It is a real claim, not a hole, so it is representable — but only as a genuine
        // zero. Declaring bytes without files is the doctoring case and still fails.
        if delta.files.is_empty() && delta.bytes != 0 {
            return Err(format!(
                "component delta {} declares {} bytes but names no files — only a zero-byte \
                 crossing may name none",
                delta.id, delta.bytes
            ));
        }
        let Some((_, raw)) = PACKAGED_WEIGHTS_FILE_INVENTORIES
            .iter()
            .find(|(path, _)| *path == delta.source.path)
        else {
            return Err(format!(
                "component delta {} cites {} which is not a compiled weights file inventory",
                delta.id, delta.source.path
            ));
        };
        let digest = format!("{:x}", Sha256::digest(raw.as_bytes()));
        if digest != delta.source.sha256 {
            return Err(format!(
                "component delta {} inventory digest mismatch for {}: recorded {} actual {digest}",
                delta.id, delta.source.path, delta.source.sha256
            ));
        }
        let inventory: serde_json::Value = serde_json::from_str(raw).map_err(|error| {
            format!(
                "weights inventory {} does not parse: {error}",
                delta.source.path
            )
        })?;
        let files = inventory
            .get("files")
            .and_then(|files| files.as_object())
            .ok_or_else(|| format!("weights inventory {} has no files map", delta.source.path))?;
        let mut total: u64 = 0;
        for file in &delta.files {
            let size = files
                .get(file)
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| {
                    format!(
                        "component delta {} sums {} which the inventory {} does not size",
                        delta.id, file, delta.source.path
                    )
                })?;
            // Keeps the zero-row rule above airtight: a row that names files must sum positive,
            // so "no files" stays the ONLY way a delta reaches zero.
            if size == 0 {
                return Err(format!(
                    "component delta {} sums {} which the inventory {} sizes at zero",
                    delta.id, file, delta.source.path
                ));
            }
            total = total.saturating_add(size);
        }
        // `total == 0` is NOT rejected on its own: with no files it is the honest zero crossing
        // (guarded above), and a row that names files cannot reach zero (guarded just above).
        // What is rejected is a declared byte count the cited files do not entail — which is what
        // a zeroed, inflated or re-pointed row looks like.
        if total != delta.bytes {
            return Err(format!(
                "component delta {} declares {} bytes but its cited files sum to {total} — the \
                 delta must equal the shipped file sizes it names",
                delta.id, delta.bytes
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Anchor currency: the model's own loader closure (sc-22511).
// ---------------------------------------------------------------------------------------------

/// The checked-in loader-closure declarations — the CURRENT value of every declared model's
/// currency key. Derived at the pinned inference revision by `scripts/anchor-loader-closure.mjs`.
///
/// Parsed here so `cargo test` can hold the store to its declarations (every packaged anchor's
/// `(model, lane)` must be declared; an attestation must name the pin the file was derived at).
/// The runtime admission seam never reads it (sc-22738): there is no packaged accessor, and no
/// anchor, bound or curve lookup takes an `AnchorLoaderClosures`.
pub const PACKAGED_ANCHOR_LOADER_CLOSURES: &str =
    include_str!("../../../config/anchor-loader-closures.json");

/// Must equal the `digestVersion` of the checked-in file. Two versions answer different questions,
/// so a version bump is refused at parse rather than silently comparing digests derived under
/// different rules.
pub const ANCHOR_LOADER_CLOSURE_VERSION: &str = "anchor-loader-closure v2";

/// One `(model, backend lane)`'s declared loader closure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnchorLoaderClosure {
    /// For a CATALOG ALIAS only (sc-22724): the engine provider id this model id resolves to
    /// (`z_image_edit` → `z_image_turbo`). The inference tree never names the alias, so the
    /// derivation asks its literal rule of the engine id and hashes it into the closure text.
    /// Absent for every model that is its own engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_id: Option<String>,
    /// The loader entry points the closure is rooted at, repo-relative in the inference tree.
    pub entry_points: Vec<String>,
    /// The digest of the closure's source content. This is what an anchor is compared against.
    pub digest: String,
    pub closure_file_count: usize,
    /// The resolved file list, checked in so a digest change is answerable — "what moved?" has to
    /// be readable from the diff without re-deriving anything.
    pub closure_files: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnchorLoaderClosures {
    #[serde(rename = "_comment", default)]
    pub comment: String,
    pub digest_version: String,
    /// The revision the digests were DERIVED at. Provenance only — deliberately never compared,
    /// for the same reason the digest does not hash it.
    pub inference_revision: String,
    /// Keyed `"<model id>:<backend lane>"`.
    pub models: BTreeMap<String, AnchorLoaderClosure>,
}

/// The declaration key for one anchor coordinate.
pub fn anchor_loader_closure_key(model_id: &str, backend: AnchorBackend) -> String {
    format!("{model_id}:{}", backend.as_key())
}

impl AnchorLoaderClosures {
    /// The declared loader-closure digest for one `(model, backend lane)`, or `None` when the
    /// coordinate is undeclared. A tooling/test accessor: the runtime compares no anchor against
    /// it (sc-22738).
    pub fn digest_for(&self, model_id: &str, backend: AnchorBackend) -> Option<&str> {
        self.models
            .get(&anchor_loader_closure_key(model_id, backend))
            .map(|closure| closure.digest.as_str())
    }
}

/// Strict parse plus the invariants serde cannot express.
pub fn load_anchor_loader_closures(raw: &str) -> Result<AnchorLoaderClosures, String> {
    let closures: AnchorLoaderClosures = serde_json::from_str(raw)
        .map_err(|error| format!("anchor loader closures do not parse: {error}"))?;
    if closures.digest_version != ANCHOR_LOADER_CLOSURE_VERSION {
        return Err(format!(
            "anchor loader closure digest version {} is not the supported \
             {ANCHOR_LOADER_CLOSURE_VERSION}",
            closures.digest_version
        ));
    }
    for (key, closure) in &closures.models {
        if closure.entry_points.is_empty() {
            return Err(format!(
                "anchor loader closure {key} declares no entry points"
            ));
        }
        if !is_sha256(&closure.digest) {
            return Err(format!(
                "anchor loader closure {key} digest {} is not a sha256",
                closure.digest
            ));
        }
        if closure.closure_files.len() != closure.closure_file_count {
            return Err(format!(
                "anchor loader closure {key} lists {} files but declares {}",
                closure.closure_files.len(),
                closure.closure_file_count
            ));
        }
        // An entry point outside the walked closure would mean the digest was derived from a
        // different root than the one declared here.
        for entry in &closure.entry_points {
            if !closure.closure_files.contains(entry) {
                return Err(format!(
                    "anchor loader closure {key} roots at {entry}, which is not in its own closure"
                ));
            }
        }
    }
    Ok(closures)
}

/// A full 40-hex git revision, as the attestation names them.
fn is_revision(value: &str) -> bool {
    value.len() == 40 && value.chars().all(|c| c.is_ascii_hexdigit())
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// The packaged store, parsed and validated once. `None` is fail-open: callers keep their
/// pre-existing floor.
pub fn packaged_memory_anchors() -> Option<&'static MemoryAnchorStore> {
    static PACKAGED: OnceLock<Option<MemoryAnchorStore>> = OnceLock::new();
    PACKAGED
        .get_or_init(|| load_memory_anchors(PACKAGED_MEMORY_ANCHORS).ok())
        .as_ref()
}

/// Whether a retained stop belongs to the precise calibration case (including its strategy,
/// geometry and fixture). The compiled evidence sources supply the case ID.
pub fn packaged_exceeded_bound_matches_case(bound: &ExceededBound, logical_case_id: &str) -> bool {
    PACKAGED_MEMORY_ANCHOR_SOURCES
        .iter()
        .find(|(path, _)| *path == bound.source.path)
        .and_then(|(_, raw)| serde_json::from_str::<serde_json::Value>(raw).ok())
        .and_then(|source| {
            source
                .get("exceededBounds")?
                .as_array()?
                .iter()
                .find(|entry| {
                    entry.get("id").and_then(serde_json::Value::as_str)
                        == Some(bound.source.record_id.as_str())
                })
                .map(|entry| {
                    entry
                        .get("logicalCaseId")
                        .and_then(serde_json::Value::as_str)
                        == Some(logical_case_id)
                })
        })
        .unwrap_or(false)
}

impl MemoryAnchorStore {
    /// The BINDING measured lower bound for one request, or `None` (sc-22738).
    ///
    /// Binding means: same identity on every axis a measured point is keyed on, and request
    /// geometry at or above the bound's on every axis. Among the survivors the LARGEST footprint
    /// wins — several bounds may cover one request once a cell has been stopped at more than one
    /// geometry, and the strongest true inequality is the useful one.
    ///
    /// Currency is NOT a conjunct, and the signature cannot express one: a bound whose loader
    /// closure has since moved refuses exactly what it refused when measured. The moved closure is
    /// the probe tooling's cue to stop at the cell again, never the runtime's cue to forget it.
    pub fn binding_exceeded_bound(&self, query: ExceededBoundQuery<'_>) -> Option<&ExceededBound> {
        self.exceeded_bounds
            .iter()
            .filter(|bound| {
                // A regime row's stop bounds that regime's composition, not the cell's.
                bound.regime.is_none() && bound.matches_request(query)
            })
            .max_by_key(|bound| bound.observed_footprint_bytes)
    }

    /// The unique anchor for one `(model, backend lane, tier, transformer variant, decoder)`
    /// coordinate. The pipeline axes are part of the key, not a post-filter: the corpus measures no
    /// dev-vs-distilled pair at a common regime, so one variant's anchor may not price the other's
    /// render.
    pub fn anchor_for(
        &self,
        model_id: &str,
        backend: AnchorBackend,
        tier: &str,
        transformer_variant: Ltx25TransformerVariant,
        decoder: Ltx25Decoder,
    ) -> Option<&MemoryAnchor> {
        self.anchors.iter().find(|anchor| {
            anchor.model_id == model_id
                && anchor.backend == backend
                && anchor.tier == tier
                // An anchor whose record stated no pipeline axes (`None`) answers no variant-keyed
                // lookup: it certifies neither variant, so it must not stand in for either.
                && anchor.transformer_variant == Some(transformer_variant)
                && anchor.decoder == Some(decoder)
        })
    }

    /// The unique VIDEO anchor for one `(model, backend lane, tier, transformer variant, decoder)`
    /// coordinate where the pipeline axes are OPTIONAL on both sides (sc-22736): an LTX-2.5
    /// request carries both and resolves exactly as [`Self::anchor_for`] does; a request on a
    /// video route that has no such axes at all (Wan 2.2, SCAIL-2, LTX-2.3) resolves the axis-free
    /// multi-frame anchor of its cell. The match is on `Option` EQUALITY, never on a wildcard: an
    /// axis-free anchor still answers no variant-keyed lookup, and an axis-keyed anchor answers no
    /// axis-free one. A single-frame axis-free row is an IMAGE anchor and is not a video anchor
    /// under any spelling — the mirror of [`Self::image_anchor_for`]'s refusal to hand a video
    /// anchor to an image request.
    pub fn video_anchor_for(
        &self,
        model_id: &str,
        backend: AnchorBackend,
        tier: &str,
        transformer_variant: Option<Ltx25TransformerVariant>,
        decoder: Option<Ltx25Decoder>,
    ) -> Option<&MemoryAnchor> {
        self.anchors.iter().find(|anchor| {
            anchor.model_id == model_id
                && anchor.backend == backend
                && anchor.tier == tier
                && anchor.transformer_variant == transformer_variant
                && anchor.decoder == decoder
                && anchor.geometry.frames > 1
        })
    }

    /// The unique anchor for one `(model, backend lane, tier)` coordinate on a lane whose pipeline
    /// has no transformer-variant / decoder axis — the candle image lane (sc-22509).
    ///
    /// This is not a laxer spelling of [`Self::anchor_for`]: an anchor that DOES declare those axes
    /// is a different cell and is deliberately not returned here, so a video anchor can never be
    /// borrowed by an image request that simply omitted them.
    pub fn image_anchor_for(
        &self,
        model_id: &str,
        backend: AnchorBackend,
        tier: &str,
    ) -> Option<&MemoryAnchor> {
        self.anchors.iter().find(|anchor| {
            anchor.model_id == model_id
                && anchor.backend == backend
                && anchor.tier == tier
                && anchor.transformer_variant.is_none()
                && anchor.decoder.is_none()
        })
    }

    /// Two-anchor lookup for one model quant (`SW-7417`, `SW-7418`, `E1`, `D5`, `E7`).
    ///
    /// Reads both `regime_anchors` and `anchors`, never crosses transformer-variant / decoder
    /// axes, skips overlay/LoRA rows, and NEVER consults loader-closure digests or currency
    /// (`E7`). Respects explicit [`AnchorRole`] annotations so no row can stand in for the other
    /// anchor.
    pub fn anchors_for_model_quant(&self, key: &ModelQuantKey<'_>) -> ModelQuantAnchors<'_> {
        let anchors = self.exact_anchors_for_model_quant(key);
        // An untagged dense catalog artifact is captured under `default`, while the worker
        // reports its concrete BF16 precision. Prefer explicit BF16 evidence, if any.
        if key.tier == "bf16"
            && anchors.resident.is_none()
            && anchors.optimized.is_none()
            && anchors.interim_source.is_none()
        {
            self.exact_anchors_for_model_quant(&ModelQuantKey {
                tier: "default",
                ..*key
            })
        } else {
            anchors
        }
    }

    fn exact_anchors_for_model_quant(&self, key: &ModelQuantKey<'_>) -> ModelQuantAnchors<'_> {
        let matches_quant = |anchor: &MemoryAnchor| {
            anchor.model_id == key.model_id
                && anchor.backend == key.backend
                && anchor.tier == key.tier
                && anchor.transformer_variant == key.transformer_variant
                && anchor.decoder == key.decoder
                && (anchor.overlay.is_none() || (anchor.identity_resident_bytes.is_some()
                    && crate::memory_calibration::is_native_identity_target(
                        &anchor.model_id, &anchor.provider, &anchor.mode,
                        anchor.overlay.as_deref().unwrap_or("none"))))
                && anchor.regime != Some(AnchorRegime::Lora)
                // A second resident SIZE is never the cell's resident or optimized anchor: it
                // was rendered at a different geometry and only scales the resident anchor.
                && anchor.regime != Some(AnchorRegime::ResidentLarge)
        };

        let is_fully_optimized = |anchor: &MemoryAnchor| match anchor.anchor_role {
            Some(role) => role.is_optimized(),
            None => {
                anchor.regime == Some(AnchorRegime::Optimized)
                    || (anchor.measured_regime.decode_tiled
                        && anchor.measured_regime.transformer_windowed
                        && anchor.measured_regime.attention_chunked
                        && anchor.measured_regime.staged)
            }
        };

        let is_true_resident = |anchor: &MemoryAnchor| match anchor.anchor_role {
            Some(role) => role.is_resident(),
            None => {
                anchor.regime == Some(AnchorRegime::Resident)
                    || (!anchor.measured_regime.decode_tiled
                        && !anchor.measured_regime.transformer_windowed
                        && !anchor.measured_regime.attention_chunked
                        && (!anchor.measured_regime.staged
                            || anchor.staged_residency_unconditional
                            || anchor.staged_residency_structurally_not_applicable))
            }
        };

        let optimized = self
            .regime_anchors
            .iter()
            .find(|anchor| matches_quant(anchor) && is_fully_optimized(anchor))
            .or_else(|| {
                self.anchors
                    .iter()
                    .find(|anchor| matches_quant(anchor) && is_fully_optimized(anchor))
            });

        let resident = self
            .regime_anchors
            .iter()
            .find(|anchor| matches_quant(anchor) && is_true_resident(anchor))
            .or_else(|| {
                self.anchors
                    .iter()
                    .find(|anchor| matches_quant(anchor) && is_true_resident(anchor))
            });

        // Base or regime derivation row (e.g. Candle staged lane-default row or an explicitly
        // tagged partial `:optimized` capture retained as `Interim`) usable as a D5 interim
        // derivation source before the campaign captures the full optimized endpoint.
        let interim_source = self
            .anchors
            .iter()
            .chain(self.regime_anchors.iter())
            .find(|anchor| {
                matches_quant(anchor)
                    && match anchor.anchor_role {
                        Some(AnchorRole::Interim) => true,
                        Some(_) => false,
                        None => !is_fully_optimized(anchor),
                    }
            });

        let resident_large = self.regime_anchors.iter().find(|anchor| {
            anchor.model_id == key.model_id
                && anchor.backend == key.backend
                && anchor.tier == key.tier
                && anchor.transformer_variant == key.transformer_variant
                && anchor.decoder == key.decoder
                && anchor.overlay.is_none()
                && anchor.regime == Some(AnchorRegime::ResidentLarge)
        });

        ModelQuantAnchors {
            resident,
            optimized,
            interim_source,
            resident_large,
        }
    }

    /// The measured resident growth of one image model on one backend: its `resident_large`
    /// regime anchor paired with the SAME tier's resident anchor (the pair a campaign captured).
    ///
    /// Resident activation growth is a property of the architecture and the activation dtype, not
    /// of the weights' storage tier, so one measured pair prices every tier's resident anchor:
    /// the request tier contributes its own measured intercept ([`ResidentGrowth::price`]'s
    /// `base`) and the pair contributes only the per-pixel slope. `None` when no tier of the model
    /// carries a complete pair.
    pub fn resident_growth(
        &self,
        model_id: &str,
        backend: AnchorBackend,
    ) -> Option<ResidentGrowth> {
        self.regime_anchors
            .iter()
            .filter(|anchor| {
                anchor.model_id == model_id
                    && anchor.backend == backend
                    && anchor.transformer_variant.is_none()
                    && anchor.decoder.is_none()
                    && anchor.overlay.is_none()
                    && anchor.regime == Some(AnchorRegime::ResidentLarge)
            })
            .find_map(|large| {
                let small = self
                    .anchors_for_model_quant(&ModelQuantKey::image(model_id, backend, &large.tier))
                    .resident?;
                ResidentGrowth::from_pair(small, large)
            })
    }

    /// Compute the canonical anchor-geometry minimum summary for one model quant (`SW-7418`,
    /// `E1`, `D5`, `AC2`, `AC3`).
    pub fn cell_minimum(&self, key: &ModelQuantKey<'_>) -> CellMinimumSummary {
        if let Some(estimates) = self.calibration_estimates(key) {
            let mut summary = estimates.anchors().minimum_at_anchor_geometry();
            if summary.basis == CellMinimumBasis::Measured {
                summary.basis = CellMinimumBasis::AnchorDerived;
            }
            let historical = self.anchors_for_model_quant(key);
            if let (Some(minimum), Some(resident)) = (summary.minimum_bytes, historical.resident) {
                if estimates
                    .anchors()
                    .resident
                    .is_some_and(|derived| derived.geometry == resident.geometry)
                {
                    summary.minimum_bytes = Some(minimum.min(resident.measured_peak_bytes()));
                }
            }
            return summary;
        }
        self.anchors_for_model_quant(key)
            .minimum_at_anchor_geometry()
    }

    /// The measured optimized anchor for `key`, if retained in `regime_anchors` or `anchors`.
    pub fn optimized_anchor_for(&self, key: &ModelQuantKey<'_>) -> Option<&MemoryAnchor> {
        self.anchors_for_model_quant(key).optimized
    }

    /// The measured resident anchor for `key`, if retained in `regime_anchors` or `anchors`.
    pub fn resident_anchor_for(&self, key: &ModelQuantKey<'_>) -> Option<&MemoryAnchor> {
        self.anchors_for_model_quant(key).resident
    }
}

/// Model-quant identity for two-anchor lookups (`SW-7417`, `SW-7418`, `E1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelQuantKey<'a> {
    pub model_id: &'a str,
    pub backend: AnchorBackend,
    pub tier: &'a str,
    pub transformer_variant: Option<Ltx25TransformerVariant>,
    pub decoder: Option<Ltx25Decoder>,
}

impl<'a> ModelQuantKey<'a> {
    pub const fn image(model_id: &'a str, backend: AnchorBackend, tier: &'a str) -> Self {
        Self {
            model_id,
            backend,
            tier,
            transformer_variant: None,
            decoder: None,
        }
    }

    pub const fn video(
        model_id: &'a str,
        backend: AnchorBackend,
        tier: &'a str,
        transformer_variant: Option<Ltx25TransformerVariant>,
        decoder: Option<Ltx25Decoder>,
    ) -> Self {
        Self {
            model_id,
            backend,
            tier,
            transformer_variant,
            decoder,
        }
    }

    pub const fn llm_vlm(model_id: &'a str, backend: AnchorBackend, tier: &'a str) -> Self {
        Self {
            model_id,
            backend,
            tier,
            transformer_variant: None,
            decoder: None,
        }
    }

    pub fn canonical_id(&self) -> String {
        canonical_model_quant_id(
            self.model_id,
            self.backend,
            self.tier,
            self.transformer_variant,
            self.decoder,
        )
    }
}

pub(crate) fn canonical_model_quant_id(
    model_id: &str,
    backend: AnchorBackend,
    tier: &str,
    transformer_variant: Option<Ltx25TransformerVariant>,
    decoder: Option<Ltx25Decoder>,
) -> String {
    if transformer_variant.is_some() || decoder.is_some() {
        format!(
            "{model_id}:{}:{tier}:{}:{}",
            backend.as_key(),
            variant_key_opt(transformer_variant),
            decoder_key_opt(decoder),
        )
    } else {
        format!("{model_id}:{}:{tier}", backend.as_key())
    }
}

/// Basis of a cell's anchor-geometry minimum (`SW-7418`, `E1`, `D5`, `AC2`, `AC3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellMinimumBasis {
    Measured,
    AnchorDerived,
    None,
}

impl CellMinimumBasis {
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::AnchorDerived => "anchor_derived",
            Self::None => "none",
        }
    }
}

/// Canonical anchor-geometry minimum and two-anchor report for one model quant (`SW-7418`, `E1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellMinimumSummary {
    pub minimum_bytes: Option<u64>,
    pub basis: CellMinimumBasis,
    pub source_anchor_id: Option<String>,
    pub resident_anchor_id: Option<String>,
    pub resident_peak_bytes: Option<u64>,
    pub optimized_anchor_id: Option<String>,
    pub optimized_peak_bytes: Option<u64>,
    /// When both anchors exist and the resident anchor is derivable, the D5 resident-derived
    /// estimate of the optimized composition at the optimized anchor's geometry (report-only).
    pub resident_derived_optimized_bytes: Option<u64>,
}

/// Resident, optimized, and optional D5 interim anchors for one model quant (`E1`, `D5`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelQuantAnchors<'a> {
    /// Measured peak with no memory optimization engaged (or the staged capture for an
    /// always-staging engine such as MLX `minimax_h3_image`).
    pub resident: Option<&'a MemoryAnchor>,
    /// Measured peak with every equivalent measure engaged (`regime: optimized`).
    pub optimized: Option<&'a MemoryAnchor>,
    /// Lane-default derivation row (e.g. Candle staged row) usable for D5 interim derivation when
    /// `optimized` is not yet captured.
    pub interim_source: Option<&'a MemoryAnchor>,
    /// The resident composition measured again at a strictly larger geometry (`regime:
    /// resident_large`). Never a minimum anchor; see [`MemoryAnchorStore::resident_growth`].
    pub resident_large: Option<&'a MemoryAnchor>,
}

/// Qwen Lightning's Candle overlay witnesses were retained as executed gated
/// records rather than as independent overlay-free anchors. Read them directly
/// from the packaged corpus and use only matching-composition phase floors.
/// They cannot supply a calibration fingerprint or load authorization.
#[derive(Debug)]
struct CheckpointPhaseObservation {
    tier: String,
    geometry: AnchorGeometry,
    shape: AnchorLoadShape,
    regime: AnchorMeasuredRegime,
    active: AnchorPhaseBytes,
    allocator: AnchorPhaseBytes,
    overall: u64,
}

fn qwen_lightning_candle_observations() -> &'static [CheckpointPhaseObservation] {
    static OBSERVATIONS: std::sync::OnceLock<Vec<CheckpointPhaseObservation>> =
        std::sync::OnceLock::new();
    OBSERVATIONS.get_or_init(|| {
        PACKAGED_MEMORY_ANCHOR_SOURCES
            .iter()
            .filter(|(path, _)| {
                path.starts_with("docs/calibration/sw-f398/qwen-image-edit-2511-lightning-")
                    && path.contains("-candle")
            })
            .flat_map(|(_, raw)| {
                let bundle: serde_json::Value =
                    serde_json::from_str(raw).expect("packaged calibration corpus");
                bundle["records"].as_array().cloned().unwrap_or_default()
            })
            .filter_map(|record| {
                let target = &record["target"];
                if record["backend"] != "candle"
                    || target["modelId"] != "qwen_image_edit_2511_lightning"
                    || target["provider"] != "qwen_image_edit"
                    || target["overlay"] != "lora"
                    || target["mode"] != "edit_image"
                    || !matches!(
                        record["evidenceScope"].as_str(),
                        Some("authoritative" | "candidate")
                    )
                    || record["loadability"]["result"] != "passed"
                    || record["diagnostics"]["execution"] != "executed"
                {
                    return None;
                }
                let engaged = record["strategy"]["engagedRungs"].as_array()?;
                let has = |rung: &str| engaged.iter().any(|entry| entry.as_str() == Some(rung));
                let bytes = |phase: &str, field: &str| {
                    record["observedMemory"][phase][field]
                        .as_u64()
                        .filter(|b| *b > 0)
                };
                let phases = |field| {
                    Some(AnchorPhaseBytes {
                        conditioning: bytes("conditioning", field)?,
                        denoise: bytes("denoise", field)?,
                        decode: bytes("decode", field)?,
                    })
                };
                Some(CheckpointPhaseObservation {
                    tier: target["tier"].as_str()?.to_owned(),
                    geometry: AnchorGeometry {
                        width: u32::try_from(target["geometry"]["width"].as_u64()?).ok()?,
                        height: u32::try_from(target["geometry"]["height"].as_u64()?).ok()?,
                        frames: u32::try_from(target["geometry"]["frames"].as_u64()?).ok()?,
                        fps: None,
                    },
                    shape: serde_json::from_value(record["loadShape"].clone()).ok()?,
                    regime: AnchorMeasuredRegime {
                        staged: has("staged_residency"),
                        decode_tiled: has("bounded_decode"),
                        attention_chunked: has("bounded_attention"),
                        transformer_windowed: has("bounded_transformer_residency"),
                    },
                    active: phases("activeBytes")?,
                    allocator: phases("allocatorBytes")?,
                    overall: bytes("overall", "allocatorBytes")?,
                })
            })
            .collect()
    })
}

/// Runtime-only, base-derived estimates. The source IDs remain those of the
/// canonical model's measured anchors. These values must not be serialized as
/// independently measured anchors or used as artifact authorization receipts.
#[derive(Debug)]
pub struct CalibrationEstimates {
    resident: Option<MemoryAnchor>,
    optimized: Option<MemoryAnchor>,
    interim_source: Option<MemoryAnchor>,
}

impl CalibrationEstimates {
    pub fn anchors(&self) -> ModelQuantAnchors<'_> {
        ModelQuantAnchors {
            resident: self.resident.as_ref(),
            optimized: self.optimized.as_ref(),
            interim_source: self.interim_source.as_ref(),
            resident_large: None,
        }
    }
}

impl MemoryAnchorStore {
    /// Derive a built-in checkpoint's endpoints from its canonical model. Keep
    /// component accounting and measured mode/adapter overhead from retained
    /// compatible evidence, without using its measurements as another base pair.
    pub fn calibration_estimates(&self, key: &ModelQuantKey<'_>) -> Option<CalibrationEstimates> {
        let parent = crate::registry::calibration_parent(key.model_id)?;
        let parent_key = ModelQuantKey {
            model_id: &parent.model_id,
            backend: key.backend,
            tier: parent.tier(key.tier),
            transformer_variant: key.transformer_variant,
            decoder: key.decoder,
        };
        let anchors = self.anchors_for_model_quant(&parent_key);
        if anchors.resident.is_none() || anchors.optimized.is_none() {
            return None;
        }
        let child = self
            .anchors
            .iter()
            .chain(&self.regime_anchors)
            .filter(|anchor| {
                anchor.model_id == key.model_id
                    && anchor.backend == key.backend
                    && anchor.tier == key.tier
                    && anchor.transformer_variant == key.transformer_variant
                    && anchor.decoder == key.decoder
                    && anchor.regime != Some(AnchorRegime::ResidentLarge)
                    && (anchor.overlay.is_none()
                        || (key.model_id == "qwen_image_edit_2511_lightning"
                            && anchor.overlay.as_deref() == Some("lora")))
            })
            .collect::<Vec<_>>();
        let required_adapter_bytes =
            crate::registry::calibration_parent_adapter_bytes(key.model_id);
        let estimate = |anchor: &MemoryAnchor| {
            let mut derived = anchor.clone();
            if required_adapter_bytes > 0 {
                let add_adapter = |peaks: &mut AnchorPhaseBytes| {
                    peaks.denoise = peaks.denoise.saturating_add(required_adapter_bytes);
                    if !anchor.measured_regime.staged {
                        peaks.conditioning =
                            peaks.conditioning.saturating_add(required_adapter_bytes);
                        peaks.decode = peaks.decode.saturating_add(required_adapter_bytes);
                    }
                };
                add_adapter(&mut derived.phase_active_peak_bytes);
                if let Some(peaks) = derived.phase_allocator_envelope_bytes.as_mut() {
                    add_adapter(peaks);
                }
                derived.overall_allocator_envelope_bytes = derived
                    .overall_allocator_envelope_bytes
                    .saturating_add(required_adapter_bytes);
            }
            let compatible = child.iter().copied().filter(|historical| {
                historical.geometry == anchor.geometry
                    && historical.measured_regime == anchor.measured_regime
                    && historical.load_shape == anchor.load_shape
            });
            if let (Some(base), Some(target)) = (
                anchor.resolved_component_bytes(),
                child
                    .iter()
                    .find_map(|history| history.resolved_component_bytes()),
            ) {
                let delta = ComponentBytes {
                    conditioning: target.conditioning.saturating_sub(base.conditioning),
                    transformer: target.transformer.saturating_sub(base.transformer),
                    decoder: target.decoder.saturating_sub(base.decoder),
                };
                let bytes = if anchor.measured_regime.staged {
                    AnchorPhaseBytes {
                        conditioning: delta.conditioning,
                        denoise: delta.transformer,
                        decode: delta.decoder,
                    }
                } else {
                    AnchorPhaseBytes {
                        conditioning: delta.total(),
                        denoise: delta.total(),
                        decode: delta.total(),
                    }
                };
                let add = |phase: &mut AnchorPhaseBytes| {
                    phase.conditioning = phase.conditioning.saturating_add(bytes.conditioning);
                    phase.denoise = phase.denoise.saturating_add(bytes.denoise);
                    phase.decode = phase.decode.saturating_add(bytes.decode);
                };
                add(&mut derived.phase_active_peak_bytes);
                if let Some(phase) = &mut derived.phase_allocator_envelope_bytes {
                    add(phase);
                }
                derived.overall_allocator_envelope_bytes = derived
                    .overall_allocator_envelope_bytes
                    .saturating_add(bytes.conditioning.max(bytes.denoise).max(bytes.decode));
                derived.component_bytes = Some(ComponentBytes {
                    conditioning: base.conditioning.saturating_add(delta.conditioning),
                    transformer: base.transformer.saturating_add(delta.transformer),
                    decoder: base.decoder.saturating_add(delta.decoder),
                });
            }
            // Qwen 2.1 Turbo loads the same MLX tower and DiT, and half-width
            // decoder weights. Only subtract that proven resident difference
            // during phases whose decoder is definitely co-resident. Retained
            // measurements below can still establish a larger phase floor.
            if key.model_id == "qwen_image_2_1_turbo" && key.backend == AnchorBackend::Mlx {
                if let Some(components) = derived.component_bytes.as_mut() {
                    const BASE_DECODER_BYTES: u64 = 1_350_961_616;
                    const TURBO_DECODER_BYTES: u64 = 675_480_808;
                    if components.decoder == BASE_DECODER_BYTES {
                        components.decoder = TURBO_DECODER_BYTES;
                        let reduction = BASE_DECODER_BYTES - TURBO_DECODER_BYTES;
                        let reduce = |peaks: &mut AnchorPhaseBytes| {
                            peaks.decode = peaks.decode.saturating_sub(reduction);
                            if !anchor.measured_regime.staged {
                                peaks.conditioning = peaks.conditioning.saturating_sub(reduction);
                                peaks.denoise = peaks.denoise.saturating_sub(reduction);
                            }
                        };
                        reduce(&mut derived.phase_active_peak_bytes);
                        if let Some(peaks) = &mut derived.phase_allocator_envelope_bytes {
                            reduce(peaks);
                        }
                        if !anchor.measured_regime.staged {
                            derived.overall_allocator_envelope_bytes = derived
                                .overall_allocator_envelope_bytes
                                .saturating_sub(reduction);
                        }
                    }
                }
            }
            for history in compatible {
                // A mode/adapter can have additional non-weight working storage.
                // Retain its measured positive phase delta at a matched composition;
                // the ordinary geometry law then scales from this reference point.
                let envelope = |base: &mut AnchorPhaseBytes, observed: AnchorPhaseBytes| {
                    base.conditioning = base.conditioning.max(observed.conditioning);
                    base.denoise = base.denoise.max(observed.denoise);
                    base.decode = base.decode.max(observed.decode);
                };
                envelope(
                    &mut derived.phase_active_peak_bytes,
                    history.phase_active_peak_bytes,
                );
                if let (Some(base), Some(observed)) = (
                    &mut derived.phase_allocator_envelope_bytes,
                    history.phase_allocator_envelope_bytes,
                ) {
                    envelope(base, observed);
                }
                derived.overall_allocator_envelope_bytes = derived
                    .overall_allocator_envelope_bytes
                    .max(history.overall_allocator_envelope_bytes);
                derived.mode = history.mode.clone();
                derived.reference_count = history.reference_count;
                if let Some(mode_components) = &history.mode_component_bytes {
                    derived
                        .mode_component_bytes
                        .get_or_insert_with(BTreeMap::new)
                        .extend(mode_components.clone());
                }
            }
            if key.model_id == "qwen_image_edit_2511_lightning"
                && key.backend == AnchorBackend::Candle
            {
                for history in qwen_lightning_candle_observations()
                    .iter()
                    .filter(|history| {
                        history.tier == key.tier
                            && history.geometry == anchor.geometry
                            && history.shape == anchor.load_shape
                            && history.regime == anchor.measured_regime
                    })
                {
                    let envelope = |base: &mut AnchorPhaseBytes, observed: AnchorPhaseBytes| {
                        base.conditioning = base.conditioning.max(observed.conditioning);
                        base.denoise = base.denoise.max(observed.denoise);
                        base.decode = base.decode.max(observed.decode);
                    };
                    envelope(&mut derived.phase_active_peak_bytes, history.active);
                    if let Some(allocator) = derived.phase_allocator_envelope_bytes.as_mut() {
                        envelope(allocator, history.allocator);
                    }
                    derived.overall_allocator_envelope_bytes = derived
                        .overall_allocator_envelope_bytes
                        .max(history.overall);
                }
            }
            derived
        };
        Some(CalibrationEstimates {
            resident: anchors.resident.map(estimate),
            optimized: anchors.optimized.map(estimate),
            interim_source: anchors.interim_source.map(estimate),
        })
    }
}

/// Resident activation growth measured between two resident renders of one model at two sizes
/// (the cell's resident anchor and its `resident_large` regime anchor).
///
/// Why two points: the single-point image law ([`MemoryAnchor::derive_phase_peaks`]) has to
/// assume how activations grow — the full `heads x tokens²` score tensor in denoise and a decode
/// residue linear in pixels. Every Candle engine runs fused or budget-chunked attention and decodes
/// with a mostly fixed working set, so that assumption prices a 4 MP resident render at roughly
/// twice what it measures. Two measured sizes replace the assumption with the measured slope.
///
/// The slope is per inference-canvas pixel and per phase, clamped at zero: a smaller second
/// measurement (allocator noise) never credits a larger request below a measured peak.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentGrowth {
    /// Canvas pixels of the small (resident anchor) render.
    pub small_pixels: u64,
    /// Canvas pixels of the large (`resident_large`) render.
    pub large_pixels: u64,
    /// Per-phase peak bytes the large render measured above the small one, floored at zero.
    pub growth: AnchorPhaseBytes,
}

impl ResidentGrowth {
    /// Pair a cell's resident anchor with its `resident_large` anchor. Refuses a pair that is not
    /// one model, backend and tier; that is not two unbounded, equally staged still renders; or
    /// whose large render is not strictly larger.
    pub fn from_pair(small: &MemoryAnchor, large: &MemoryAnchor) -> Option<Self> {
        if large.regime != Some(AnchorRegime::ResidentLarge)
            || small.regime == Some(AnchorRegime::ResidentLarge)
            || small.model_id != large.model_id
            || small.backend != large.backend
            || small.tier != large.tier
            || small.underived_reason.is_some()
            || large.underived_reason.is_some()
            || small.geometry.frames != 1
            || large.geometry.frames != 1
            || small.measured_regime != large.measured_regime
            || large.measured_regime.decode_tiled
            || large.measured_regime.attention_chunked
            || large.measured_regime.transformer_windowed
        {
            return None;
        }
        let small_pixels =
            canvas_pixels(&small.provider, small.geometry.width, small.geometry.height);
        let large_pixels =
            canvas_pixels(&large.provider, large.geometry.width, large.geometry.height);
        if large_pixels <= small_pixels || small_pixels == 0 {
            return None;
        }
        let rise = |large: u64, small: u64| large.saturating_sub(small);
        let (l, s) = (large.phase_active_peak_bytes, small.phase_active_peak_bytes);
        Some(Self {
            small_pixels,
            large_pixels,
            growth: AnchorPhaseBytes {
                conditioning: rise(l.conditioning, s.conditioning),
                denoise: rise(l.denoise, s.denoise),
                decode: rise(l.decode, s.decode),
            },
        })
    }

    /// Price a RESIDENT request of `batch` x `width` x `height` from `base` — the request tier's
    /// own resident anchor, which must be the same model and backend as the pair and itself an
    /// unbounded still render — by adding the measured per-pixel growth for the canvas pixels the
    /// request renders beyond `base`'s.
    ///
    /// A request at or below `base`'s size prices at `base`'s measured peaks (never credited
    /// below a measurement). Between the two measured sizes the line is an upper bound of any
    /// convex growth. Past the large measured size the line is only sound when attention cannot
    /// grow quadratically, so `extrapolate` (the provider's declared bounded attention) must be
    /// set or the request is refused. A prompt above [`DEFAULT_CONDITIONING_TOKENS`] is refused:
    /// the pair measured neither prompt length.
    pub fn price(
        &self,
        base: &MemoryAnchor,
        width: u32,
        height: u32,
        batch: u32,
        conditioning_tokens: Option<u32>,
        extrapolate: bool,
    ) -> Option<AnchorDerivedPhases> {
        if width == 0
            || height == 0
            || batch == 0
            || base.regime == Some(AnchorRegime::ResidentLarge)
            || base.underived_reason.is_some()
            || base.geometry.frames != 1
            || base.measured_regime.decode_tiled
            || base.measured_regime.attention_chunked
            || base.measured_regime.transformer_windowed
            || conditioning_tokens.is_some_and(|tokens| tokens > DEFAULT_CONDITIONING_TOKENS)
        {
            return None;
        }
        let request_pixels =
            u128::from(canvas_pixels(&base.provider, width, height)) * u128::from(batch);
        if request_pixels > u128::from(self.large_pixels) && !extrapolate {
            return None;
        }
        let base_pixels = u128::from(canvas_pixels(
            &base.provider,
            base.geometry.width,
            base.geometry.height,
        ));
        let extra = request_pixels.saturating_sub(base_pixels);
        let span = u128::from(self.large_pixels - self.small_pixels);
        let grow = |peak: u64, rise: u64| -> Option<u64> {
            let added = (u128::from(rise) * extra).div_ceil(span);
            u64::try_from(u128::from(peak) + added).ok()
        };
        let peaks = base.phase_active_peak_bytes;
        Some(AnchorDerivedPhases {
            conditioning: positive_u64(grow(peaks.conditioning, self.growth.conditioning)?)?,
            denoise: positive_u64(grow(peaks.denoise, self.growth.denoise)?)?,
            decode: positive_u64(grow(peaks.decode, self.growth.decode)?)?,
        })
    }
}

fn canvas_pixels(provider: &str, width: u32, height: u32) -> u64 {
    let (width, height) = inference_canvas(provider, width, height);
    u64::from(width) * u64::from(height)
}

const fn positive_u64(bytes: u64) -> Option<u64> {
    if bytes == 0 {
        None
    } else {
        Some(bytes)
    }
}

impl<'a> ModelQuantAnchors<'a> {
    /// Derive a partly optimized composition between the resident and optimized anchors (`SW-7418`
    /// / `MMA-2`, `E1`, `AC1`).
    ///
    /// Follows `REQUIREMENTS.md` E1 directly: starts from the resident anchor's phase
    /// decomposition (charging exact component drops for `staged` / `transformer_window` and never
    /// attributing untiled VAE decode activation savings to `staged`), and substitutes the
    /// optimized anchor's measured bounded phase terms only for the bounded measures the
    /// composition actually engages (accounting for un-windowed transformer residency carried into
    /// decode/denoise when `transformer_window` is off), clamping each phase to `[opt, res]` at
    /// matching geometry.
    ///
    /// Guarantees at the common geometry:
    /// * Resident composition -> resident anchor peak.
    /// * Fully optimized composition -> optimized anchor peak.
    /// * Any partly optimized composition -> lies between the optimized and resident anchor peaks.
    pub fn derive_between_anchors(
        &self,
        request: &ImageDeriveRequest,
        components: ComponentBytes,
        facts: ArchitectureFacts,
    ) -> Option<AnchorDerivedPhases> {
        let res = self.resident?;
        let opt = self.optimized?;
        if res.identity_resident_bytes != opt.identity_resident_bytes
            || res.reference_count != opt.reference_count
        {
            return None;
        }
        if res.geometry.frames != 1
            || opt.geometry.frames != 1
            || request.width == 0
            || request.height == 0
            || request.batch == 0
        {
            return None;
        }
        let mut scale_req = OptimizedImageScaleRequest::new(request.width, request.height);
        scale_req.batch = request.batch;
        scale_req.conditioning_tokens = request.conditioning_tokens;
        scale_req.reference_count = res.reference_count;

        let res_phases = res.scale_optimized_image_peak(&scale_req, facts)?;
        let opt_phases = opt.scale_optimized_image_peak(&scale_req, facts)?;

        if res.id == opt.id {
            return Some(opt_phases);
        }

        let regime = request.regime;
        let opt_reg = opt.measured_regime;
        let res_reg = res.measured_regime;

        let req_tiled = regime.decode_tile.is_some();
        let req_attn = regime.attention_chunk_scores.is_some();
        let req_win = regime.transformer_window.is_some();

        // Exact endpoint matches guarantee E1's resident -> res_phases and optimized -> opt_phases
        // invariants even when a lane drops conditioning via streaming/deferred load shape.
        if regime.staged == opt_reg.staged
            && req_tiled == opt_reg.decode_tiled
            && req_attn == opt_reg.attention_chunked
            && req_win == opt_reg.transformer_windowed
            && regime.transformer_window.is_none_or(|w| w <= 1)
        {
            return Some(opt_phases);
        }
        if regime.staged == res_reg.staged
            && req_tiled == res_reg.decode_tiled
            && req_attn == res_reg.attention_chunked
            && req_win == res_reg.transformer_windowed
        {
            return Some(res_phases);
        }

        let clamp_between = |value: u64, opt_val: u64, res_val: u64| -> u64 {
            let (lo, hi) = if opt_val <= res_val {
                (opt_val, res_val)
            } else {
                (res_val, opt_val)
            };
            value.clamp(lo, hi)
        };

        let opt_transformer = if opt_reg.transformer_windowed {
            windowed_transformer_bytes(components.transformer, Some(1), facts.transformer_blocks)
        } else {
            components.transformer
        };
        let req_transformer = windowed_transformer_bytes(
            components.transformer,
            regime.transformer_window,
            facts.transformer_blocks,
        );
        let extra_transformer_over_opt = req_transformer.saturating_sub(opt_transformer);
        let transformer_drop_from_res = components.transformer.saturating_sub(req_transformer);

        // 1. Conditioning phase: staged residency drops non-conditioning weights.
        let conditioning = if !res_reg.staged && opt_reg.staged && regime.staged {
            opt_phases.conditioning
        } else {
            res_phases.conditioning
        };

        // 2. Denoise phase:
        //    - When bounded attention is engaged (and measured by `opt`), substitute `opt`'s
        //      measured bounded-attention denoise term and add back un-engaged residency
        //      (`conditioning` when `!staged`, extra transformer blocks when not 1-window).
        //    - Otherwise start from `res`'s denoise phase and charge only exact component drops
        //      (`conditioning` when `staged`, transformer window drop when windowed).
        let denoise = if !res_reg.attention_chunked && opt_reg.attention_chunked && req_attn {
            let mut val = opt_phases.denoise;
            if opt_reg.staged && !regime.staged {
                val = val.saturating_add(components.conditioning);
            }
            if opt_reg.transformer_windowed {
                val = val.saturating_add(extra_transformer_over_opt);
            }
            clamp_between(val, opt_phases.denoise, res_phases.denoise)
        } else if !opt_reg.attention_chunked
            && !res_reg.transformer_windowed
            && opt_reg.transformer_windowed
            && req_win
        {
            let mut val = opt_phases.denoise;
            if opt_reg.staged && !regime.staged {
                val = val.saturating_add(components.conditioning);
            }
            val = val.saturating_add(extra_transformer_over_opt);
            clamp_between(val, opt_phases.denoise, res_phases.denoise)
        } else if !opt_reg.attention_chunked
            && !opt_reg.transformer_windowed
            && !res_reg.staged
            && opt_reg.staged
        {
            if regime.staged {
                opt_phases.denoise
            } else {
                res_phases.denoise
            }
        } else {
            let mut val = res_phases.denoise;
            if !res_reg.staged && opt_reg.staged && regime.staged {
                val = val.saturating_sub(components.conditioning);
            }
            if !res_reg.transformer_windowed && req_win {
                val = val.saturating_sub(transformer_drop_from_res);
            }
            clamp_between(val, opt_phases.denoise, res_phases.denoise)
        };

        // 3. Decode phase:
        //    - When tiled decode is engaged (and measured by `opt`), substitute `opt`'s measured
        //      tiled decode term and add back any un-engaged residency (`conditioning` when
        //      `!staged`, and un-windowed transformer bytes carried into decode when
        //      `transformer_window` is off).
        //    - When tiled decode is OFF, start from `res`'s untiled decode phase and subtract only
        //      exact component drops (`conditioning` when `staged`, transformer window drop when
        //      windowed) — NEVER attributing untiled VAE decode activation savings to `staged`.
        let decode = if !res_reg.decode_tiled && opt_reg.decode_tiled && req_tiled {
            let mut val = opt_phases.decode;
            if opt_reg.staged && !regime.staged {
                val = val.saturating_add(components.conditioning);
            }
            if opt_reg.transformer_windowed {
                val = val.saturating_add(extra_transformer_over_opt);
            }
            clamp_between(val, opt_phases.decode, res_phases.decode)
        } else if !opt_reg.decode_tiled
            && !opt_reg.transformer_windowed
            && !res_reg.staged
            && opt_reg.staged
        {
            if regime.staged {
                opt_phases.decode
            } else {
                res_phases.decode
            }
        } else {
            let mut val = res_phases.decode;
            if !res_reg.staged && opt_reg.staged && regime.staged {
                val = val.saturating_sub(components.conditioning);
            }
            if !res_reg.transformer_windowed && req_win {
                val = val.saturating_sub(transformer_drop_from_res);
            }
            clamp_between(val, opt_phases.decode, res_phases.decode)
        };

        Some(AnchorDerivedPhases {
            conditioning,
            denoise,
            decode,
        })
    }

    /// Derive a partly optimized composition between both anchors using the store's own recorded
    /// `component_bytes` and `architecture_facts` with zero model-file reads (`SW-7418`, `AC1`).
    pub fn derive_between_anchors_from_store(
        &self,
        request: &ImageDeriveRequest,
    ) -> Option<AnchorDerivedPhases> {
        let components = self
            .resident
            .and_then(MemoryAnchor::resolved_component_bytes)
            .or_else(|| {
                self.optimized
                    .and_then(MemoryAnchor::resolved_component_bytes)
            })?;
        let facts = self
            .resident
            .and_then(MemoryAnchor::resolved_architecture_facts)
            .or_else(|| {
                self.optimized
                    .and_then(MemoryAnchor::resolved_architecture_facts)
            })
            .unwrap_or_default();
        self.derive_between_anchors(request, components, facts)
    }

    /// Canonical minimum at the anchor geometry for this model quant (`SW-7418`, `E1`, `D5`,
    /// `AC2`, `AC3`).
    pub fn minimum_at_anchor_geometry(&self) -> CellMinimumSummary {
        let resident_anchor_id = self.resident.map(|a| a.id.clone());
        let resident_peak_bytes = self.resident.map(MemoryAnchor::measured_peak_bytes);
        let optimized_anchor_id = self.optimized.map(|a| a.id.clone());
        let optimized_peak_bytes = self.optimized.map(MemoryAnchor::measured_peak_bytes);

        if let Some(opt) = self.optimized {
            let resident_derived_optimized_bytes = self.resident.and_then(|res| {
                if res.id == opt.id || res.underived_reason.is_some() {
                    return None;
                }
                if res.geometry.frames == 1 {
                    let components = res.resolved_component_bytes()?;
                    let facts = res.resolved_architecture_facts().unwrap_or_default();
                    let req =
                        OptimizedImageScaleRequest::new(opt.geometry.width, opt.geometry.height);
                    res.derive_d5_interim_image_minimum(&req, components, facts)
                        .map(AnchorDerivedPhases::peak_bytes)
                } else {
                    res.derive_d5_interim_video_minimum(
                        opt.geometry.width,
                        opt.geometry.height,
                        opt.geometry.frames,
                        None,
                        0,
                    )
                    .map(AnchorDerivedPhases::peak_bytes)
                }
            });
            let (minimum_bytes, source_anchor_id) = match self.resident {
                Some(res)
                    if res.geometry == opt.geometry
                        && res.measured_peak_bytes() < opt.measured_peak_bytes() =>
                {
                    (res.measured_peak_bytes(), res.id.clone())
                }
                _ => (opt.measured_peak_bytes(), opt.id.clone()),
            };
            return CellMinimumSummary {
                minimum_bytes: Some(minimum_bytes),
                basis: CellMinimumBasis::Measured,
                source_anchor_id: Some(source_anchor_id),
                resident_anchor_id,
                resident_peak_bytes,
                optimized_anchor_id,
                optimized_peak_bytes,
                resident_derived_optimized_bytes,
            };
        }

        let mut best_d5: Option<(&MemoryAnchor, u64)> = None;
        for candidate in [self.interim_source, self.resident].into_iter().flatten() {
            if candidate.underived_reason.is_some() {
                continue;
            }
            let derived = if candidate.geometry.frames == 1 {
                candidate.resolved_component_bytes().and_then(|components| {
                    let facts = candidate.resolved_architecture_facts().unwrap_or_default();
                    let req = OptimizedImageScaleRequest::new(
                        candidate.geometry.width,
                        candidate.geometry.height,
                    );
                    candidate.derive_d5_interim_image_minimum(&req, components, facts)
                })
            } else {
                candidate.derive_d5_interim_video_minimum(
                    candidate.geometry.width,
                    candidate.geometry.height,
                    candidate.geometry.frames,
                    None,
                    0,
                )
            };
            if let Some(phases) = derived {
                let mut candidate_min = phases.peak_bytes().min(candidate.measured_peak_bytes());
                if let Some(res) = self.resident {
                    if res.geometry == candidate.geometry {
                        candidate_min = candidate_min.min(res.measured_peak_bytes());
                    }
                }
                let replace = match best_d5 {
                    None => true,
                    Some((_, current_min)) => candidate_min < current_min,
                };
                if replace {
                    best_d5 = Some((candidate, candidate_min));
                }
            }
        }
        if let Some((base, minimum_bytes)) = best_d5 {
            return CellMinimumSummary {
                minimum_bytes: Some(minimum_bytes),
                basis: CellMinimumBasis::AnchorDerived,
                source_anchor_id: Some(base.id.clone()),
                resident_anchor_id,
                resident_peak_bytes,
                optimized_anchor_id,
                optimized_peak_bytes,
                resident_derived_optimized_bytes: None,
            };
        }

        CellMinimumSummary {
            minimum_bytes: None,
            basis: CellMinimumBasis::None,
            source_anchor_id: None,
            resident_anchor_id,
            resident_peak_bytes,
            optimized_anchor_id,
            optimized_peak_bytes,
            resident_derived_optimized_bytes: None,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Derivation.
// ---------------------------------------------------------------------------------------------

/// The workload axes the derivation prices. Geometry is the requested output; the three regime
/// flags translate the engaged rung composition and materialization shape of the candidate being
/// graded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnchorDeriveRequest {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    /// `bounded_decode` engaged: decode is tile-bounded ([`decode_tiled_bound_bytes`]).
    pub decode_tiled: bool,
    /// `bounded_transformer_residency` engaged: denoise holds one window instead of the full
    /// transformer ([`DENOISE_WINDOWED_BASE_BYTES`]).
    pub transformer_windowed: bool,
    /// Deferred materialization: conditioning holds no transformer weights
    /// ([`COND_DEFERRED_BOUND_BYTES`]).
    pub deferred_materialization: bool,
}

/// Per-phase working-set estimates; admission uses their maximum. MLX image estimates return
/// active bytes and receive recapture uncertainty in the worker; MLX video estimates already
/// include it here. Candle retains its existing lane accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnchorDerivedPhases {
    pub conditioning: u64,
    pub denoise: u64,
    pub decode: u64,
}

impl AnchorDerivedPhases {
    pub const fn peak_bytes(self) -> u64 {
        let mut peak = self.conditioning;
        if self.denoise > peak {
            peak = self.denoise;
        }
        if self.decode > peak {
            peak = self.decode;
        }
        peak
    }
}

/// One phase's raw (pre-margin) video estimate: the bytes, and whether they reuse the anchor's
/// OWN measured intercept (`anchored`) rather than a cell-blind architecture bound — the flag the
/// sibling+delta fall-through keys its adds on (see `derive_video_phase_estimates_raw`).
#[derive(Debug, Clone, Copy)]
struct RawPhaseEstimate {
    bytes: i128,
    anchored: bool,
}

/// The two halves of one IMAGE derivation, `[conditioning, denoise, decode]` each: the components
/// the request's regime holds resident in each phase, and the activation residue the law scales
/// onto them. Their per-phase sum is [`MemoryAnchor::derive_phase_peaks`]; the activation half
/// alone is [`MemoryAnchor::derive_phase_activation_residues`].
#[derive(Debug, Clone, Copy)]
struct ImagePhaseSplit {
    resident: [i128; 3],
    activation: [i128; 3],
}

/// The three raw phase estimates of one video derivation.
#[derive(Debug, Clone, Copy)]
struct RawVideoPhaseEstimates {
    conditioning: RawPhaseEstimate,
    denoise: RawPhaseEstimate,
    decode: RawPhaseEstimate,
}

/// Latent token count: spatial patches x latent temporal depth (ceil mappings so an off-lattice
/// request rounds up, never down).
fn latent_tokens(width: u32, height: u32, frames: u32) -> i128 {
    let patches_w = (u64::from(width)).div_ceil(LTX_LATENT_PATCH_EDGE_PX);
    let patches_h = (u64::from(height)).div_ceil(LTX_LATENT_PATCH_EDGE_PX);
    let latent_frames = 1 + u64::from(frames)
        .saturating_sub(1)
        .div_ceil(LTX_TEMPORAL_SCALE);
    i128::from(patches_w) * i128::from(patches_h) * i128::from(latent_frames)
}

fn voxels(width: u32, height: u32, frames: u32) -> i128 {
    i128::from(width) * i128::from(height) * i128::from(frames)
}

/// Widen one derived phase estimate by [`ANCHOR_ALLOCATOR_ENVELOPE_MARGIN`] in integer bytes.
///
/// A non-positive pre-margin value is NOT clamped to zero: an extrapolation that ran below the
/// anchor far enough to go negative has left the law's domain, and a 0-byte peak would admit
/// anything. `None` fails open to the caller's floor instead.
fn widened(bytes: i128) -> Option<u64> {
    widened_by(bytes, ANCHOR_ALLOCATOR_ENVELOPE_MARGIN)
}

/// MLX admission uses active allocations. Its cache is elastic, so a historical cache
/// high-water is not mandatory RAM. Preserve the other backend's existing accounting.
fn video_admission_bytes(bytes: i128, backend: AnchorBackend) -> Option<u64> {
    if backend == AnchorBackend::Mlx {
        widened_by(bytes, MLX_ACTIVE_RECAPTURE_SPREAD)
    } else {
        widened(bytes)
    }
}

fn widened_by(bytes: i128, margin: f64) -> Option<u64> {
    if bytes <= 0 {
        return None;
    }
    let bytes = u64::try_from(bytes).ok()?;
    let widened = (bytes as f64 * (1.0 + margin)).ceil();
    (widened.is_finite() && widened < u64::MAX as f64).then_some(widened as u64)
}

/// The workload axes of [`MemoryAnchor::derive_image_phase_peaks`], the candle lane's entry point
/// onto the derivation law: geometry and the staging flag only. A composition deeper than staged
/// is priced at the staged working set through this entry point (no rung parameters travel with
/// it); [`ImageDeriveRequest`] carries the full regime for the law itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnchorImageDeriveRequest {
    pub width: u32,
    pub height: u32,
    /// `staged_residency` engaged for the candidate being graded. A composition WITHOUT it runs the
    /// text encoder co-resident through denoise and decode, which the staged anchor does not price.
    pub staged_residency: bool,
}

impl MemoryAnchor {
    /// Derive the per-phase peak estimate for one requested video workload from this anchor.
    ///
    /// * conditioning: anchored intercept + [`COND_PER_TOKEN_BYTES`] per latent token, or the
    ///   deferred-materialization bound.
    /// * denoise: anchored intercept + [`DENOISE_PER_TOKEN_BYTES`] per latent token (attention
    ///   transient bounded by the declared chunk parameter, so no super-linear term), or the
    ///   windowed-residency intercept plus the same slope.
    /// * decode: anchored intercept + [`DECODE_PER_VOXEL_BYTES`] per output voxel, or the
    ///   tile-bounded estimate ([`decode_tiled_bound_bytes`]).
    ///
    /// REGIME GUARD: a phase priced from the anchor's own measured intercept requires the anchor to
    /// have been measured in that phase's UNBOUNDED regime. A deferred-materialization anchor
    /// carries no transformer residency in its conditioning peak; a windowed anchor carries one
    /// AvDiT block instead of 48 in its denoise peak; a tiled anchor carries a tile workspace
    /// instead of the full decode working set. Reusing any of those for an unbounded request would
    /// under-estimate by the whole omitted residency, so the derivation refuses instead.
    ///
    /// Returns `None` on degenerate geometry, on a regime the anchor cannot price, and on any
    /// extrapolation that runs non-positive; every estimate is widened by
    /// [`ANCHOR_ALLOCATOR_ENVELOPE_MARGIN`].
    pub fn derive_video_phase_peaks(
        &self,
        request: AnchorDeriveRequest,
    ) -> Option<AnchorDerivedPhases> {
        let raw = self.derive_video_phase_estimates_raw(request)?;
        Some(AnchorDerivedPhases {
            conditioning: video_admission_bytes(raw.conditioning.bytes, self.backend)?,
            denoise: video_admission_bytes(raw.denoise.bytes, self.backend)?,
            decode: video_admission_bytes(raw.decode.bytes, self.backend)?,
        })
    }

    /// The video law's raw (pre-margin) per-phase estimates, shared by the exact-cell path above
    /// and the sibling+delta fall-through ([`MemoryAnchorStore::derive_video_phase_peaks_for_cell`],
    /// which adds its component delta BEFORE the shared margin is applied). Each phase carries an
    /// `anchored` flag: `true` when the estimate reuses the anchor's OWN measured intercept (and
    /// therefore embeds the anchor cell's component set — the part a crossed-axis delta must
    /// re-price), `false` when it is an architecture bound
    /// ([`COND_DEFERRED_BOUND_BYTES`] / [`DENOISE_WINDOWED_BASE_BYTES`] /
    /// [`decode_tiled_bound_bytes`]), which is cell-blind by construction and documented to
    /// upper-bound every variant/decoder already.
    fn derive_video_phase_estimates_raw(
        &self,
        request: AnchorDeriveRequest,
    ) -> Option<RawVideoPhaseEstimates> {
        if request.width == 0 || request.height == 0 || request.frames == 0 {
            return None;
        }
        // Every per-token coefficient in this law is an LTX-2.5 pipeline fact keyed on the
        // transformer variant and decoder. An anchor that states no such axes has no fitted law
        // (sc-22736): a video route without those axes (Wan 2.2, SCAIL-2, LTX-2.3) is priced ONLY at
        // and below its own measured point, and an image anchor (single frame, sc-22509) is not a
        // video anchor at all. Consulted BEFORE the underived flag below, because the ONLY reason
        // a video anchor is stamped underived is this very absence of axes — and the measured-point
        // bound is exactly the "validates its measured point and prices nothing beyond it" the
        // reason states. It fits nothing, so, like the image law, it does not consult the flag.
        if self.transformer_variant.is_none() || self.decoder.is_none() {
            return self.measured_point_bound_raw(request);
        }
        // An anchor marked underived validates its measured point and prices nothing (epic 22505
        // feature-end fix round): every lane law carries this refusal so the store's statement and
        // the runtime behaviour cannot disagree.
        if self.underived_reason.is_some() {
            return None;
        }
        if !self.measured_regime_prices(request) {
            return None;
        }
        let anchor_tokens = latent_tokens(
            self.geometry.width,
            self.geometry.height,
            self.geometry.frames,
        );
        let anchor_voxels = voxels(
            self.geometry.width,
            self.geometry.height,
            self.geometry.frames,
        );
        let tokens = latent_tokens(request.width, request.height, request.frames);
        let voxels = voxels(request.width, request.height, request.frames);

        let phase = |bytes: i128, anchored: bool| RawPhaseEstimate { bytes, anchored };
        let conditioning = if request.deferred_materialization {
            phase(i128::from(COND_DEFERRED_BOUND_BYTES), false)
        } else {
            phase(
                i128::from(self.phase_active_peak_bytes.conditioning)
                    + COND_PER_TOKEN_BYTES * (tokens - anchor_tokens),
                true,
            )
        };
        let denoise = if request.transformer_windowed {
            phase(
                i128::from(DENOISE_WINDOWED_BASE_BYTES) + DENOISE_PER_TOKEN_BYTES * tokens,
                false,
            )
        } else {
            phase(
                i128::from(self.phase_active_peak_bytes.denoise)
                    + DENOISE_PER_TOKEN_BYTES * (tokens - anchor_tokens),
                true,
            )
        };
        let decode = if request.decode_tiled {
            phase(decode_tiled_bound_bytes(voxels), false)
        } else {
            phase(
                i128::from(self.phase_active_peak_bytes.decode)
                    + DECODE_PER_VOXEL_BYTES * (voxels - anchor_voxels),
                true,
            )
        };
        Some(RawVideoPhaseEstimates {
            conditioning,
            denoise,
            decode,
        })
    }

    /// REGIME GUARD (anchor vs request), shared by the fitted video law and the measured-point
    /// bound: a phase priced from the anchor's own measured intercept requires the anchor to have
    /// run that phase UNBOUNDED. A deferred-materialization anchor carries no transformer
    /// residency in its conditioning peak; a windowed anchor carries one block instead of the
    /// whole transformer in its denoise peak; a tiled anchor carries a tile workspace instead of
    /// the full decode working set. Reusing any of those for an unbounded request would
    /// under-estimate by the whole omitted residency.
    fn measured_regime_prices(&self, request: AnchorDeriveRequest) -> bool {
        let anchor_deferred = self.load_shape == AnchorLoadShape::DeferredMaterialization;
        !((!request.deferred_materialization && anchor_deferred)
            || (!request.transformer_windowed && self.measured_regime.transformer_windowed)
            || (!request.decode_tiled && self.measured_regime.decode_tiled))
    }

    /// The MEASURED-POINT BOUND for a video anchor that states no pipeline axes (sc-22736): Wan 2.2,
    /// SCAIL-2 and LTX-2.3 anchors, whose routes have no `(transformer variant, decoder)` and for
    /// which no per-token coefficient has been measured.
    ///
    /// Such an anchor prices nothing BEYOND its measured point — the law above has no slope for it
    /// and none is invented here — but it does bound every request the measured render DOMINATES:
    /// a request at no more output pixels and no more frames than the anchor, under a regime the
    /// anchor's measured intercepts price ([`Self::measured_regime_prices`]), cannot exceed the
    /// anchor's own per-phase peaks, so each phase is estimated AT the anchor's measured intercept
    /// (widened by the shared allocator margin by the caller, like every anchored term). Pixels
    /// rather than latent tokens because the token lattice is a per-model fact this law does not
    /// know, and pixels are lattice-free and aspect-symmetric — a portrait bucket is bounded by
    /// its landscape twin; frames per axis because the temporal lattice is likewise unknown.
    ///
    /// A request bounding a phase the anchor measured unbounded (a tiled decode against an untiled
    /// anchor, a deferred request against an eager one) is still priced at the unbounded measured
    /// intercept: bounding only shrinks that phase's working set, so the measured peak remains an
    /// upper bound — no architecture constant is substituted, because every such constant in this
    /// module is an LTX-2.5 fact.
    ///
    /// `None` for a single-frame anchor (an image anchor is not a video anchor), a degenerate
    /// geometry, a request the anchor does not dominate, or a regime it cannot price — each of
    /// which leaves the caller on its analytic floor.
    fn measured_point_bound_raw(
        &self,
        request: AnchorDeriveRequest,
    ) -> Option<RawVideoPhaseEstimates> {
        if self.geometry.frames <= 1
            || request.width == 0
            || request.height == 0
            || request.frames == 0
        {
            return None;
        }
        let request_pixels = u64::from(request.width) * u64::from(request.height);
        let anchor_pixels = u64::from(self.geometry.width) * u64::from(self.geometry.height);
        if request_pixels > anchor_pixels || request.frames > self.geometry.frames {
            return None;
        }
        if !self.measured_regime_prices(request) {
            return None;
        }
        let phase = |bytes: u64| RawPhaseEstimate {
            bytes: i128::from(bytes),
            anchored: true,
        };
        Some(RawVideoPhaseEstimates {
            conditioning: phase(self.phase_active_peak_bytes.conditioning),
            denoise: phase(self.phase_active_peak_bytes.denoise),
            decode: phase(self.phase_active_peak_bytes.decode),
        })
    }

    /// The derivation law (sc-22663, epic 22657 E3) — see the *Image derivation law* section
    /// comment for the law itself. This is the ONE law both image lanes price from; the lane
    /// entry points [`Self::derive_image_phase_peaks`] (candle) and
    /// [`Self::derive_mlx_image_phase_peaks`] (MLX) are thin translations onto it.
    ///
    /// `components` are the resident byte sizes of the measured model's text encoder, transformer
    /// and decoder at the anchor's tier (the worker reads them off the live provider contract);
    /// `facts` are the architecture facts the rung ratios need, each optional and each leaving
    /// its residue unscaled when absent.
    ///
    /// IDENTITY GUARD: an anchor carrying LTX pipeline axes or a multi-frame measured geometry is
    /// refused — those are the video law's. Both backend lanes are priced here; the lane shims
    /// pin the lane.
    ///
    /// REGIME GUARD (anchor vs request): a phase the anchor measured under a bounded rung carries
    /// that rung's bounded working set, so it cannot price the same phase UNBOUNDED and such a
    /// request is refused; a request bounded in the same phase reuses the bounded residue
    /// unscaled, the anchor row recording no rung parameters. The anchor's residency shape
    /// (staged or resident) is NOT a guard: it only decides which components its measured peaks
    /// contained, and the request's own shape decides which are re-added.
    ///
    /// DOMAIN GUARD: a phase whose measured peak is below the component set it is decomposed
    /// against is refused (see the section comment) — the residue is never clamped to zero.
    ///
    /// Returns `None` on degenerate geometry, a zero rung parameter or a tile whose overlap is not
    /// below its edge, a refused identity/regime, a phase outside the law's domain, or a phase
    /// that prices to zero bytes (a zero peak would admit anything).
    pub fn derive_phase_peaks(
        &self,
        request: &ImageDeriveRequest,
        components: ComponentBytes,
        facts: ArchitectureFacts,
    ) -> Option<AnchorDerivedPhases> {
        let split = self.derive_image_phase_split(request, components, facts)?;
        Some(AnchorDerivedPhases {
            conditioning: positive(split.resident[0] + split.activation[0])?,
            denoise: positive(split.resident[1] + split.activation[1])?,
            decode: positive(split.resident[2] + split.activation[2])?,
        })
    }

    /// The ACTIVATION half of [`Self::derive_phase_peaks`], phase by phase: the anchor's measured
    /// residue after the components are subtracted, re-scaled for the request's geometry, batch,
    /// prompt length and engaged rungs — and NOT re-adding any component byte.
    ///
    /// This is what a caller that already prices the model's wired weights itself needs (sc-22665,
    /// epic 22657 E4): the MLX worker's estimate floor composes its own contract-decomposed weights
    /// term with this residue instead of the lane's geometry-blind generic headroom, so the
    /// request's tile, attention chunk and transformer window reach the estimate. A caller that
    /// wants the whole priced peak, components included, calls [`Self::derive_phase_peaks`].
    ///
    /// Refuses exactly what [`Self::derive_phase_peaks`] refuses, the per-phase positivity of the
    /// FULL estimate included: a residue the law would not have stood behind as part of a whole
    /// peak is not handed out on its own.
    pub fn derive_phase_activation_residues(
        &self,
        request: &ImageDeriveRequest,
        components: ComponentBytes,
        facts: ArchitectureFacts,
    ) -> Option<AnchorPhaseBytes> {
        let split = self.derive_image_phase_split(request, components, facts)?;
        for phase in 0..3 {
            positive(split.resident[phase] + split.activation[phase])?;
        }
        Some(AnchorPhaseBytes {
            conditioning: u64::try_from(split.activation[0]).ok()?,
            denoise: u64::try_from(split.activation[1]).ok()?,
            decode: u64::try_from(split.activation[2]).ok()?,
        })
    }

    /// The law itself, kept as the two halves its consumers need separately: the components the
    /// REQUEST's regime holds resident in each phase, and the activation residue the law scales
    /// onto them. `[conditioning, denoise, decode]` in both, in `i128` because the sum is what the
    /// positivity guard is defined on — an intermediate is never clamped.
    fn derive_image_phase_split(
        &self,
        request: &ImageDeriveRequest,
        components: ComponentBytes,
        facts: ArchitectureFacts,
    ) -> Option<ImagePhaseSplit> {
        if request.width == 0 || request.height == 0 || request.batch == 0 {
            return None;
        }
        if self.transformer_variant.is_some() || self.decoder.is_some() || self.geometry.frames != 1
        {
            return None;
        }
        // The law scales by the canvas the provider RENDERS on, not the output size it hands back
        // ([`inference_canvas`]): both sides, so a provider that upsamples small outputs onto a
        // fixed working canvas is not priced as if its activations tracked the output.
        let (anchor_width, anchor_height) =
            inference_canvas(&self.provider, self.geometry.width, self.geometry.height);
        let (request_width, request_height) =
            inference_canvas(&self.provider, request.width, request.height);
        let regime = request.regime;
        let measured = self.measured_regime;
        if (measured.decode_tiled && regime.decode_tile.is_none())
            || (measured.attention_chunked && regime.attention_chunk_scores.is_none())
            || (measured.transformer_windowed && regime.transformer_window.is_none())
        {
            return None;
        }
        if regime
            .decode_tile
            .is_some_and(|tile| tile.edge == 0 || tile.stride().is_none())
            || regime.attention_chunk_scores == Some(0)
            || regime.transformer_window == Some(0)
        {
            return None;
        }

        let conditioning = i128::from(components.conditioning);
        let transformer = i128::from(components.transformer);
        let decoder = i128::from(components.decoder);
        let identity = i128::from(self.identity_resident_bytes.unwrap_or(0));
        let everything = conditioning + transformer + decoder + identity;

        // Residue per phase: the measured peak minus the components resident in that phase under
        // the ANCHOR's regime. Staged drops the text encoder before denoise and the transformer
        // before decode (the candle three-stage path); resident holds all three throughout. A
        // measured peak BELOW its resident set is outside the law's domain (the counters did not
        // see the weights the regime claims resident, so the subtraction says nothing about the
        // activation working set) and refuses the request rather than clamping to zero.
        let (anchor_cond, anchor_den, anchor_dec) = if measured.staged {
            (
                conditioning + identity,
                transformer + identity,
                decoder + identity,
            )
        } else {
            (everything, everything, everything)
        };
        let residue = |peak: u64, resident: i128| {
            let residue = i128::from(peak) - resident;
            (residue >= 0).then_some(residue)
        };
        let peaks = self.phase_active_peak_bytes;
        let cond_residue = residue(peaks.conditioning, anchor_cond)?;
        let den_residue = residue(peaks.denoise, anchor_den)?;
        let dec_residue = residue(peaks.decode, anchor_dec)?;

        // Geometry. Pixel counts need no fact; token counts need the VAE scale and patch size.
        let batch = i128::from(request.batch);
        let anchor_pixels = i128::from(anchor_width) * i128::from(anchor_height);
        let request_pixels = i128::from(request_width) * i128::from(request_height);
        // The anchor's records do not carry the prompt length they were measured with, so the
        // anchor side of every token ratio is the documented default; the request side is its
        // own count floored at that default (a shorter prompt is never credited — erring large).
        let default_tokens = i128::from(DEFAULT_CONDITIONING_TOKENS);
        let conditioning_tokens = i128::from(
            request
                .conditioning_tokens
                .unwrap_or(DEFAULT_CONDITIONING_TOKENS),
        )
        .max(default_tokens);
        let token_stride = match (facts.vae_spatial_scale, facts.patch_size) {
            (Some(scale), Some(patch)) if scale > 0 && patch > 0 => {
                Some(i128::from(scale) * i128::from(patch))
            }
            _ => None,
        };
        // Joint-attention sequence length of one sample: image tokens plus conditioning tokens.
        let tokens = |width: u32, height: u32, conditioning_tokens: i128| {
            token_stride.map(|stride| {
                div_ceil_i128(i128::from(width), stride) * div_ceil_i128(i128::from(height), stride)
                    + conditioning_tokens
            })
        };
        let anchor_tokens = tokens(anchor_width, anchor_height, default_tokens);
        let request_tokens = tokens(request_width, request_height, conditioning_tokens);
        // Linear activation ratio: tokens when the facts allow, else pixels; batch multiplies.
        let (linear_num, linear_den) = match (request_tokens, anchor_tokens) {
            (Some(request_tokens), Some(anchor_tokens)) if anchor_tokens > 0 => {
                (request_tokens * batch, anchor_tokens)
            }
            _ => (request_pixels * batch, anchor_pixels),
        };

        // Resident components under the REQUEST's regime. The window applies wherever the
        // transformer is counted: windowed residency materializes one window at a time for the
        // whole render, not just inside denoise.
        let windowed_transformer = i128::from(windowed_transformer_bytes(
            components.transformer,
            regime.transformer_window,
            facts.transformer_blocks,
        ));
        let (request_cond, request_den, request_dec) = if regime.staged {
            (
                conditioning + identity,
                windowed_transformer + identity,
                decoder + identity,
            )
        } else {
            let all = conditioning + windowed_transformer + decoder + identity;
            (all, all, all)
        };

        // Conditioning: prompt-shaped, so the residue scales with batch and with the prompt's
        // conditioning tokens over the default the records were measured against — never below
        // 1.0, since the records do not state their prompt length. The retained resident/staged
        // candle pairs measure it flat across 768x768 -> 1024x1024.
        let cond_activation = scale_up(cond_residue * batch, conditioning_tokens, default_tokens);

        // Denoise. With the score facts the residue splits into the full score tensor at the
        // anchor geometry (capped at the residue — the anchor cannot have held more than it
        // measured) and the rest; the rest scales linearly in tokens, the score tensor is
        // re-priced at the request geometry, or replaced by the chunk budget when chunked.
        // Without the facts the whole residue is treated as the worst-scaling term — quadratic
        // in tokens for growth, linear for shrink — and a requested chunk leaves it unscaled.
        let score_bytes = |width: u32, height: u32, conditioning: i128, batch: i128| {
            let heads = i128::from(facts.attention_heads?);
            let element = i128::from(facts.activation_dtype_width?);
            let tokens = tokens(width, height, conditioning)?;
            Some(heads * tokens * tokens * element * batch)
        };
        let den_activation = match score_bytes(anchor_width, anchor_height, default_tokens, 1) {
            Some(_) if measured.attention_chunked => {
                // The anchor's own denoise was chunked: its residue already holds a chunk
                // workspace instead of a score tensor, so there is nothing to separate out.
                scale_up(den_residue, linear_num, linear_den)
            }
            Some(anchor_scores) => {
                let non_score = den_residue - anchor_scores.min(den_residue);
                // The chunk budget is capped at the unchunked tensor at the request geometry: a
                // chunk larger than the whole tensor materializes the tensor, never more, so the
                // chunked rung can never price above the unchunked one.
                let unchunked_scores =
                    score_bytes(request_width, request_height, conditioning_tokens, batch)?;
                let score_term = match regime.attention_chunk_scores {
                    Some(chunk) => (i128::from(chunk)
                        * i128::from(facts.activation_dtype_width.unwrap_or(1)))
                    .min(unchunked_scores),
                    None => unchunked_scores,
                };
                scale_up(non_score, linear_num, linear_den) + score_term
            }
            None => {
                let quadratic_num = request_pixels * request_pixels * batch;
                let quadratic_den = anchor_pixels * anchor_pixels;
                let linear = scale_up(den_residue, request_pixels * batch, anchor_pixels);
                let quadratic = scale_up(den_residue, quadratic_num, quadratic_den);
                linear.max(quadratic)
            }
        };

        // Decode: pixel-shaped, so the residue scales in output pixels and batch. Under
        // `bounded_decode` (from an anchor measured untiled — an anchor measured tiled already
        // holds the tile working set and is not re-tiled) the scaled residue splits into the
        // NON-TILING FLOOR, carried unscaled, and the per-tile remainder, scaled by the decode
        // chunk's fraction of the image. The floor is the tile blender's two full-image
        // accumulators — output `[B, 3, H, W]` in the activation dtype plus blend weights
        // `[1, 1, H, W]` in f32 (`vae_tiling.rs::blend_plan` at the pin) — so it needs the
        // activation width; without that fact the floor is unknowable and the whole residue stays
        // unscaled. The chunk is the larger of the on-device tile and the host-transfer band
        // (`DecodeTile::chunk_pixels`), capped at the whole image. See the section comment.
        let mut dec_scaled = scale_up(dec_residue, request_pixels * batch, anchor_pixels);
        if let (Some(tile), false) = (regime.decode_tile, measured.decode_tiled) {
            if let Some(element) = facts.activation_dtype_width.filter(|width| *width > 0) {
                let floor =
                    (request_pixels * (3 * batch * i128::from(element) + 4)).min(dec_scaled);
                let chunk = tile.chunk_pixels(request_width)?.min(request_pixels);
                dec_scaled = floor + scale_up(dec_scaled - floor, chunk, request_pixels);
            }
        }
        Some(ImagePhaseSplit {
            resident: [request_cond, request_den, request_dec],
            activation: [cond_activation, den_activation, dec_scaled],
        })
    }

    /// The sc-22509 shallow entry point onto [`Self::derive_phase_peaks`], kept for the fixtures
    /// written against it. Since sc-22667 NO worker lane prices through it: the shared candle
    /// ladder (sc-22664) and the Krea 2 Turbo lane both call the law directly with the rung's own
    /// regime (`RequestRegime` from the selected parameters) and the contract's architecture
    /// facts, so a rung's tile, chunk and window reach the estimate.
    ///
    /// Pins the lane (a non-candle anchor is refused) and keeps the shallow-anchor asymmetry the
    /// candle consumers were written against: the anchor must be the staged composition with no
    /// deeper rung engaged, and the graded candidate must engage `staged_residency`. With no rung
    /// parameters and no facts the law prices every composition containing the anchor's at the
    /// shallow staged working set, which upper-bounds the deeper rungs. An anchor carrying
    /// [`MemoryAnchor::underived_reason`] is refused, as before.
    ///
    /// sc-22734 adds the one cell shape that asymmetry does not describe: a provider whose contract
    /// classifies `staged_residency` STRUCTURALLY NOT APPLICABLE has no staged composition at all,
    /// so its anchor is resident and prices a resident candidate. See
    /// [`MemoryAnchor::staged_residency_structurally_not_applicable`] for why that is sound rather
    /// than the refused resident case. The two shapes are mutually exclusive and a row that mixes
    /// them (staged anchor on an exempt cell, resident anchor on a non-exempt one) is still
    /// refused, so no packaged row's disposition moves.
    pub fn derive_image_phase_peaks(
        &self,
        request: AnchorImageDeriveRequest,
        components: ComponentBytes,
    ) -> Option<AnchorDerivedPhases> {
        if self.underived_reason.is_some() || self.backend != AnchorBackend::Candle {
            return None;
        }
        if self.measured_regime.decode_tiled
            || self.measured_regime.attention_chunked
            || self.measured_regime.transformer_windowed
        {
            return None;
        }
        // Two admissible shapes, and a cell is only ever one of them
        // ([`MemoryAnchor::staged_residency_structurally_not_applicable`]).
        let regime = match (
            self.measured_regime.staged,
            self.staged_residency_structurally_not_applicable,
        ) {
            // The ordinary cell: a staged anchor prices a staged candidate.
            (true, false) => {
                if !request.staged_residency {
                    return None;
                }
                RequestRegime::staged()
            }
            // sc-22734: a cell whose engine has NO staged composition. Its anchor is the resident
            // render — the only one that exists — and it prices a resident candidate. There is no
            // co-resident encoder above it to go unpriced, which is the whole reason the staged
            // asymmetry exists, so the law prices it the way the MLX lane prices its residents.
            (false, true) => {
                if request.staged_residency {
                    return None;
                }
                RequestRegime::resident()
            }
            // A staged anchor on a cell that declares staging impossible, or a resident anchor on a
            // cell that has a staged composition it should have been captured in: both are records
            // the law cannot honestly price, so both stay refused.
            _ => return None,
        };
        self.derive_phase_peaks(
            &ImageDeriveRequest::new(request.width, request.height, regime),
            components,
            ArchitectureFacts::default(),
        )
    }

    /// Recover each usable resident MLX phase independently. A cached conditioning capture may
    /// omit its encoder weights; that phase remains unknown without discarding a valid denoise
    /// or decode observation. These are activation residues, not complete optimized measurements.
    pub fn derive_mlx_image_activation_residues(
        &self,
        request: AnchorMlxImageDeriveRequest,
        components: ComponentBytes,
    ) -> [Option<u64>; 3] {
        if self.underived_reason.is_some()
            || self.transformer_variant.is_some()
            || self.decoder.is_some()
            || self.geometry.frames != 1
            || self.geometry.width == 0
            || self.geometry.height == 0
            || request.width == 0
            || request.height == 0
        {
            return [None; 3];
        }
        let Some(staged) = self.mlx_image_widest_composition_is_staged() else {
            return [None; 3];
        };
        // The components the anchor's own composition held in each phase: all three throughout a
        // resident render; on an always-staging engine only the phase's own component (the
        // candle staged split, `derive_image_phase_split`).
        let identity = self.identity_resident_bytes.unwrap_or(0);
        let everything = components
            .conditioning
            .saturating_add(components.transformer)
            .saturating_add(components.decoder)
            .saturating_add(identity);
        let resident = if staged {
            [
                components.conditioning.saturating_add(identity),
                components.transformer.saturating_add(identity),
                components.decoder.saturating_add(identity),
            ]
        } else {
            [everything; 3]
        };
        // Canvas, not output, on both sides ([`inference_canvas`]).
        let (request_width, request_height) =
            inference_canvas(&self.provider, request.width, request.height);
        let (anchor_width, anchor_height) =
            inference_canvas(&self.provider, self.geometry.width, self.geometry.height);
        let pixels = u128::from(request_width) * u128::from(request_height);
        let anchor_pixels = u128::from(anchor_width) * u128::from(anchor_height);
        let scale = |residue: u64, quadratic: bool| {
            let ratio = |numerator: u128, denominator: u128| {
                u128::from(residue)
                    .checked_mul(numerator)
                    .map(|n| n.div_ceil(denominator))
            };
            let linear = ratio(pixels, anchor_pixels)?;
            let scaled = if quadratic {
                linear.max(ratio(pixels * pixels, anchor_pixels * anchor_pixels)?)
            } else {
                linear
            };
            // Retain observations below their capture geometry; the fixed/workspace split is unknown.
            u64::try_from(scaled.max(u128::from(residue))).ok()
        };
        [
            self.phase_active_peak_bytes
                .conditioning
                .checked_sub(resident[0]),
            self.phase_active_peak_bytes
                .denoise
                .checked_sub(resident[1])
                .and_then(|r| scale(r, true)),
            self.phase_active_peak_bytes
                .decode
                .checked_sub(resident[2])
                .and_then(|r| scale(r, false)),
        ]
    }

    /// Whether this MLX image anchor is its lane's admissible composition, and if so whether that
    /// composition is staged: `Some(false)` for the eager unbounded RESIDENT render (every ordinary
    /// lane), `Some(true)` for the eager unbounded STAGED render of an always-staging engine
    /// ([`Self::staged_residency_unconditional`], SW-F363), `None` otherwise. Mirrors the candle
    /// law's two admissible shapes in [`Self::derive_image_phase_peaks`]: a staged anchor never
    /// prices a co-resident composition on a lane that can execute one, and a resident anchor on
    /// an always-staging lane claims a render that cannot happen, so both mixed shapes refuse.
    fn mlx_image_widest_composition_is_staged(&self) -> Option<bool> {
        if self.backend != AnchorBackend::Mlx
            || self.load_shape != AnchorLoadShape::EagerMaterialization
            || self.measured_regime.decode_tiled
            || self.measured_regime.attention_chunked
            || self.measured_regime.transformer_windowed
        {
            return None;
        }
        match (
            self.measured_regime.staged,
            self.staged_residency_unconditional,
        ) {
            (false, false) => Some(false),
            (true, true) => Some(true),
            _ => None,
        }
    }

    /// Derive the MLX image lane's non-reclaimable active working set.
    ///
    /// Reclaimable cache is retained as capture provenance only. Adding it to a physical-memory
    /// requirement contradicts `memory_calibration::Phase::non_reclaimable_bytes`: cache shrinks
    /// under pressure and its boundary reading is not simultaneous with the active high-water mark.
    /// This resident entry point preserves the source regime and materialization guards.
    pub fn derive_mlx_image_phase_peaks(
        &self,
        request: AnchorMlxImageDeriveRequest,
        components: ComponentBytes,
    ) -> Option<AnchorDerivedPhases> {
        if self.underived_reason.is_some() {
            return None;
        }
        // SW-F363: an always-staging engine's widest runnable composition is the staged one, so
        // its staged anchor prices the staged regime; every other lane keeps the resident one.
        let regime = if self.mlx_image_widest_composition_is_staged()? {
            RequestRegime::staged()
        } else {
            RequestRegime::resident()
        };
        self.derive_phase_peaks(
            &ImageDeriveRequest::new(request.width, request.height, regime),
            components,
            ArchitectureFacts::default(),
        )
    }

    /// Canonical model-quant identity string for this anchor row (`SW-7418` / `MMA-2`).
    pub fn canonical_model_quant_id(&self) -> String {
        canonical_model_quant_id(
            &self.model_id,
            self.backend,
            &self.tier,
            self.transformer_variant,
            self.decoder,
        )
    }

    /// Measured maximum across the three active phase peaks (`conditioning`, `denoise`, `decode`).
    pub const fn measured_peak_bytes(&self) -> u64 {
        let mut peak = self.phase_active_peak_bytes.conditioning;
        if self.phase_active_peak_bytes.denoise > peak {
            peak = self.phase_active_peak_bytes.denoise;
        }
        if self.phase_active_peak_bytes.decode > peak {
            peak = self.phase_active_peak_bytes.decode;
        }
        peak
    }

    /// Extra component bytes loaded only by `mode` when `mode` differs from this anchor's measured
    /// mode (`SW-7418`, `E2`), or `0` when none is recorded.
    pub fn mode_component_bytes_for(&self, mode: &str) -> u64 {
        let canonical = match mode {
            "edit" => "edit_image",
            other => other,
        };
        if canonical == self.mode {
            return 0;
        }
        self.mode_component_bytes
            .as_ref()
            .and_then(|map| map.get(canonical).or_else(|| map.get(mode)))
            .copied()
            .unwrap_or(0)
    }

    /// Component bytes for this anchor row (`SW-7417`, `SW-7418`, `E1`).
    ///
    /// Reads the row's serialized [`Self::component_bytes`] written by the extractor; keeps the
    /// verified `minimax_h3_image` fallback only for synthetic test fixtures that omit the field.
    pub fn resolved_component_bytes(&self) -> Option<ComponentBytes> {
        if let Some(components) = self.component_bytes {
            return Some(components);
        }
        minimax_h3_image_catalog_component_bytes(&self.model_id, self.backend, &self.tier)
    }

    /// Architecture facts for this anchor row (`SW-7417`, `SW-7418`, `E1`).
    ///
    /// Reads the row's serialized [`Self::architecture_facts`] written by the extractor; keeps the
    /// verified `minimax_h3_image` fallback only for synthetic test fixtures that omit the field.
    pub fn resolved_architecture_facts(&self) -> Option<ArchitectureFacts> {
        if let Some(facts) = self.architecture_facts {
            return Some(facts);
        }
        minimax_h3_image_architecture_facts(&self.model_id)
    }

    /// Optimized request regime implied by this row's `implemented_measures` (or the full four-rung
    /// optimized composition when `implemented_measures` is omitted on a synthetic fixture).
    pub fn optimized_request_regime(&self) -> RequestRegime {
        let measures = self.implemented_measures.unwrap_or(AnchorMeasuredRegime {
            staged: !self.staged_residency_structurally_not_applicable,
            decode_tiled: true,
            attention_chunked: true,
            transformer_windowed: true,
        });
        RequestRegime {
            staged: measures.staged
                || self.staged_residency_unconditional
                || self.staged_residency_required,
            decode_tile: measures.decode_tiled.then_some(DecodeTile {
                edge: 256,
                overlap: 64,
            }),
            attention_chunk_scores: measures.attention_chunked.then_some(64 * 1024 * 1024),
            transformer_window: measures.transformer_windowed.then_some(1),
        }
    }

    /// The [`RequestRegime`] that preserves this anchor's exact [`Self::measured_regime`] when
    /// invoking the existing phase estimator [`Self::derive_phase_peaks`].
    fn measured_request_regime(&self) -> RequestRegime {
        RequestRegime {
            staged: self.measured_regime.staged,
            decode_tile: self.measured_regime.decode_tiled.then_some(DecodeTile {
                edge: 256,
                overlap: 64,
            }),
            attention_chunk_scores: self
                .measured_regime
                .attention_chunked
                .then_some(64 * 1024 * 1024),
            transformer_window: self.measured_regime.transformer_windowed.then_some(1),
        }
    }

    /// Scale an untiled decode phase peak from `anchor_pixels` to `request_pixels * batch`,
    /// holding `resident_dec` fixed and scaling the activation residue `anchor_decode - resident_dec`
    /// proportionally to output pixel area × batch — the exact same scaling law used by
    /// [`Self::derive_image_phase_split`].
    fn scale_untiled_decode_phase(
        anchor_decode: u64,
        resident_dec: i128,
        request_pixels: i128,
        anchor_pixels: i128,
        batch: i128,
    ) -> Option<u64> {
        let dec_residue = i128::from(anchor_decode) - resident_dec;
        if dec_residue < 0 || anchor_pixels <= 0 || request_pixels <= 0 || batch <= 0 {
            return None;
        }
        let dec_scaled = scale_up(dec_residue, request_pixels * batch, anchor_pixels);
        positive(resident_dec + dec_scaled)
    }

    /// Scale a measured optimized image anchor to the request geometry and mode (`SW-7417`,
    /// `SW-7418`, `E2`).
    ///
    /// Per phase, bounded terms (transformer residency window, decode tile, attention score chunk)
    /// stay fixed at the anchor's measured level when engaged, while unbounded terms preserve
    /// [`Self::measured_regime`] and reuse [`Self::derive_phase_peaks`] / untiled activation-residue
    /// scaling so untiled decoders (such as `resident_and_optimized` anchors with
    /// `decode_tiled == false`) and unchunked attention scale with request geometry × batch.
    /// Geometry-dependent terms (latents, token hidden states, output decode buffer, conditioning
    /// embeddings, reference image latents/tokens) are scaled from the anchor canvas to the
    /// request canvas × batch. When `request.mode` differs from `self.mode`, mode-only component
    /// bytes from [`Self::mode_component_bytes`] and their activation are added to conditioning;
    /// any recorded `request.overlay_bytes` are added to denoise.
    ///
    /// Exact anchor geometry (`canvas == anchor_canvas`, `batch == 1`, matching reference count,
    /// matching mode, zero overlay bytes) yields zero delta and returns the anchor's exact
    /// measured peak.
    pub fn scale_optimized_image_peak(
        &self,
        request: &OptimizedImageScaleRequest,
        facts: ArchitectureFacts,
    ) -> Option<AnchorDerivedPhases> {
        if self.geometry.frames != 1
            || self.geometry.width == 0
            || self.geometry.height == 0
            || request.width == 0
            || request.height == 0
        {
            return None;
        }
        let batch = u128::from(request.batch.max(1));
        let (req_w, req_h) = inference_canvas(&self.provider, request.width, request.height);
        let (anc_w, anc_h) =
            inference_canvas(&self.provider, self.geometry.width, self.geometry.height);
        let req_pixels = u128::from(req_w) * u128::from(req_h);
        let anc_pixels = u128::from(anc_w) * u128::from(anc_h);

        let vae_scale = u128::from(facts.vae_spatial_scale.unwrap_or(8).max(1));
        let patch = u128::from(facts.patch_size.unwrap_or(2).max(1));
        let latent_channels = u128::from(facts.latent_channels.unwrap_or(16).max(1));
        let dtype_bytes = u128::from(facts.activation_dtype_width.unwrap_or(2).max(1));
        let hidden_dim = u128::from(facts.attention_heads.unwrap_or(32).max(1))
            * u128::from(facts.head_dim.unwrap_or(128).max(1));

        let vae_area = vae_scale * vae_scale;
        let token_area = vae_area * patch * patch;
        let latent_bytes =
            |pixels: u128| -> u128 { pixels.div_ceil(vae_area) * latent_channels * dtype_bytes };
        let token_state_bytes =
            |pixels: u128| -> u128 { pixels.div_ceil(token_area) * hidden_dim * dtype_bytes };
        let ref_vision_bytes = |pixels: u128| -> u128 {
            // Vision-language patch tokens (14x14 ViT patch stride) projected to hidden_dim.
            pixels.div_ceil(14 * 14) * hidden_dim * dtype_bytes
        };

        let ref_pixels_iter = |count: u32, explicit: &[(u32, u32)]| -> Vec<u128> {
            if !explicit.is_empty() {
                explicit
                    .iter()
                    .map(|&(w, h)| {
                        let (cw, ch) = inference_canvas(&self.provider, w.max(1), h.max(1));
                        u128::from(cw) * u128::from(ch)
                    })
                    .collect()
            } else {
                vec![req_pixels; count as usize]
            }
        };
        let req_refs = ref_pixels_iter(request.reference_count, &request.reference_sizes);
        let anc_refs = vec![anc_pixels; self.reference_count as usize];
        // Z-Image Edit's reference encoder and reference workspace use FP32
        // even when the denoiser uses BF16. Keep this multiplier confined to
        // reference tensors; an exact observed edit coordinate still has zero delta.
        let ref_width_ratio = if matches!(self.provider.as_str(), "z_image" | "z_image_turbo") {
            4u128.div_ceil(dtype_bytes)
        } else {
            1
        };
        let reference_denoise_bytes =
            |pixels| ref_width_ratio * (latent_bytes(pixels) + token_state_bytes(pixels));

        let prompt_tokens = u128::from(
            request
                .conditioning_tokens
                .unwrap_or(DEFAULT_CONDITIONING_TOKENS)
                .max(1),
        );
        let anc_prompt_tokens = u128::from(DEFAULT_CONDITIONING_TOKENS);

        // Cross-mode component bytes + mode-encoder activation when deriving a different job mode
        // of the same model quant (E2).
        let mode_extra_bytes = request
            .mode
            .as_deref()
            .map_or(0, |m| self.mode_component_bytes_for(m));
        let mode_activation_bytes = if mode_extra_bytes > 0 {
            u64::try_from(latent_bytes(req_pixels)).unwrap_or(u64::MAX)
        } else {
            0
        };

        // Conditioning phase: prompt embeddings + vision-encoded reference tokens.
        let req_cond_geo = batch * prompt_tokens * hidden_dim * dtype_bytes
            + req_refs.iter().copied().map(ref_vision_bytes).sum::<u128>() * ref_width_ratio;
        let anc_cond_geo = anc_prompt_tokens * hidden_dim * dtype_bytes
            + anc_refs.iter().copied().map(ref_vision_bytes).sum::<u128>() * ref_width_ratio;

        // Denoise phase: latent trajectory copies (noisy, velocity, residual) + packed hidden
        // state stream across the windowed transformer block, plus reference latents/tokens.
        let req_denoise_geo = batch
            * (3 * latent_bytes(req_pixels) + 2 * token_state_bytes(req_pixels))
            + req_refs
                .iter()
                .copied()
                .map(reference_denoise_bytes)
                .sum::<u128>();
        let anc_denoise_geo = (3 * latent_bytes(anc_pixels) + 2 * token_state_bytes(anc_pixels))
            + anc_refs
                .iter()
                .copied()
                .map(reference_denoise_bytes)
                .sum::<u128>();

        // Decode phase: when `decode_tiled` is engaged, decode tile activations stay bounded and
        // only the full latent tensor and assembled output RGBA buffer scale with area × batch.
        // When `decode_tiled` is false (e.g. a `resident_and_optimized` or resident anchor), the
        // untiled decoder activation workspace also scales with output area × batch via the
        // existing phase estimator (`derive_phase_peaks` / `scale_untiled_decode_phase`).
        let req_decode_geo = batch * (latent_bytes(req_pixels) + req_pixels * 4 * dtype_bytes);
        let anc_decode_geo = latent_bytes(anc_pixels) + anc_pixels * 4 * dtype_bytes;

        let apply_delta = |anchor_peak: u64, req_geo: u128, anc_geo: u128| -> u64 {
            let fixed_floor = u128::from(anchor_peak).saturating_sub(anc_geo);
            let adjusted = if req_geo >= anc_geo {
                u128::from(anchor_peak).saturating_add(req_geo - anc_geo)
            } else {
                u128::from(anchor_peak)
                    .saturating_sub(anc_geo - req_geo)
                    .max(fixed_floor)
            };
            u64::try_from(adjusted).unwrap_or(u64::MAX)
        };

        let measured_derived =
            if !self.measured_regime.decode_tiled || !self.measured_regime.attention_chunked {
                self.component_bytes.and_then(|components| {
                    let mut derive_req = ImageDeriveRequest::new(
                        request.width,
                        request.height,
                        self.measured_request_regime(),
                    );
                    derive_req.batch = request.batch.max(1);
                    derive_req.conditioning_tokens = request.conditioning_tokens;
                    self.derive_phase_peaks(&derive_req, components, facts)
                })
            } else {
                None
            };

        let conditioning = apply_delta(
            self.phase_active_peak_bytes.conditioning,
            req_cond_geo,
            anc_cond_geo,
        )
        .saturating_add(mode_extra_bytes)
        .saturating_add(mode_activation_bytes);
        let bounded_denoise = apply_delta(
            self.phase_active_peak_bytes.denoise,
            req_denoise_geo,
            anc_denoise_geo,
        );
        let denoise = if !self.measured_regime.attention_chunked {
            if let Some(derived) = measured_derived {
                let req_ref_den = req_refs
                    .iter()
                    .copied()
                    .map(reference_denoise_bytes)
                    .sum::<u128>();
                let anc_ref_den = anc_refs
                    .iter()
                    .copied()
                    .map(reference_denoise_bytes)
                    .sum::<u128>();
                apply_delta(derived.denoise, req_ref_den, anc_ref_den)
            } else {
                bounded_denoise
            }
        } else {
            bounded_denoise
        }
        .saturating_add(request.overlay_bytes);

        let bounded_decode = apply_delta(
            self.phase_active_peak_bytes.decode,
            req_decode_geo,
            anc_decode_geo,
        );
        let decode = if self.measured_regime.decode_tiled {
            bounded_decode
        } else if let Some(derived) = measured_derived {
            derived.decode
        } else if let Some(components) = self.component_bytes {
            let resident_dec = if self.measured_regime.staged {
                i128::from(components.decoder)
            } else {
                i128::from(components.total())
            } + i128::from(self.identity_resident_bytes.unwrap_or(0));
            Self::scale_untiled_decode_phase(
                self.phase_active_peak_bytes.decode,
                resident_dec,
                i128::try_from(req_pixels).ok()?,
                i128::try_from(anc_pixels).ok()?,
                i128::try_from(batch).ok()?,
            )
            .unwrap_or(bounded_decode)
        } else {
            bounded_decode
        };

        Some(AnchorDerivedPhases {
            conditioning,
            denoise,
            decode,
        })
    }

    /// Scale a measured optimized video anchor to the request geometry and mode (`SW-7418`, `E2`).
    ///
    /// Exact anchor geometry + mode + zero overlays returns the anchor's exact measured phase
    /// peaks. Larger `(width, height, frames)` scales latent tokens (`area * latent_frames`) and
    /// output frame buffers (`area * frames`) while keeping bounded terms fixed.
    pub fn scale_optimized_video_peak(
        &self,
        request: &OptimizedVideoScaleRequest,
        facts: ArchitectureFacts,
    ) -> Option<AnchorDerivedPhases> {
        if self.geometry.frames <= 1
            || self.geometry.width == 0
            || self.geometry.height == 0
            || request.width == 0
            || request.height == 0
            || request.frames == 0
        {
            return None;
        }
        let vae_scale = u128::from(facts.vae_spatial_scale.unwrap_or(8).max(1));
        let temporal_scale = u128::from(facts.vae_temporal_scale.unwrap_or(4).max(1));
        let patch = u128::from(facts.patch_size.unwrap_or(2).max(1));
        let latent_channels = u128::from(facts.latent_channels.unwrap_or(16).max(1));
        let dtype_bytes = u128::from(facts.activation_dtype_width.unwrap_or(2).max(1));
        let hidden_dim = u128::from(facts.attention_heads.unwrap_or(32).max(1))
            * u128::from(facts.head_dim.unwrap_or(128).max(1));

        let vae_area = vae_scale * vae_scale;
        let token_area = vae_area * patch * patch;
        let latent_frames = |frames: u32| -> u128 {
            1 + u128::from(frames)
                .saturating_sub(1)
                .div_ceil(temporal_scale)
        };
        let vid_latent_bytes = |w: u32, h: u32, f: u32| -> u128 {
            (u128::from(w) * u128::from(h)).div_ceil(vae_area)
                * latent_frames(f)
                * latent_channels
                * dtype_bytes
        };
        let vid_token_bytes = |w: u32, h: u32, f: u32| -> u128 {
            (u128::from(w) * u128::from(h)).div_ceil(token_area)
                * latent_frames(f)
                * hidden_dim
                * dtype_bytes
        };
        let vid_output_bytes = |w: u32, h: u32, f: u32| -> u128 {
            u128::from(w) * u128::from(h) * u128::from(f) * 3 * dtype_bytes
        };

        let mode_extra_bytes = request
            .mode
            .as_deref()
            .map_or(0, |m| self.mode_component_bytes_for(m));
        let mode_activation_bytes = if mode_extra_bytes > 0 {
            let start_frame_latent = (u128::from(request.width) * u128::from(request.height))
                .div_ceil(vae_area)
                * latent_channels
                * dtype_bytes;
            u64::try_from(start_frame_latent).unwrap_or(u64::MAX)
        } else {
            0
        };

        let req_den = 3 * vid_latent_bytes(request.width, request.height, request.frames)
            + 2 * vid_token_bytes(request.width, request.height, request.frames);
        let anc_den = 3 * vid_latent_bytes(
            self.geometry.width,
            self.geometry.height,
            self.geometry.frames,
        ) + 2 * vid_token_bytes(
            self.geometry.width,
            self.geometry.height,
            self.geometry.frames,
        );
        let req_dec = vid_latent_bytes(request.width, request.height, request.frames)
            + vid_output_bytes(request.width, request.height, request.frames);
        let anc_dec = vid_latent_bytes(
            self.geometry.width,
            self.geometry.height,
            self.geometry.frames,
        ) + vid_output_bytes(
            self.geometry.width,
            self.geometry.height,
            self.geometry.frames,
        );

        let apply_delta = |anchor_peak: u64, req_geo: u128, anc_geo: u128| -> u64 {
            let fixed_floor = u128::from(anchor_peak).saturating_sub(anc_geo);
            let adjusted = if req_geo >= anc_geo {
                u128::from(anchor_peak).saturating_add(req_geo - anc_geo)
            } else {
                u128::from(anchor_peak)
                    .saturating_sub(anc_geo - req_geo)
                    .max(fixed_floor)
            };
            u64::try_from(adjusted).unwrap_or(u64::MAX)
        };

        // Reuse the established fitted video phase estimator (`derive_video_phase_estimates_raw`)
        // when this anchor carries LTX-2.5 pipeline axes (`transformer_variant`, `decoder`),
        // preserving `self.load_shape` and `self.measured_regime`. For anchored phases, this yields
        // the exact measured peak at anchor geometry and scales token/voxel workspace with the
        // fitted per-token / per-voxel slopes (e.g. `DENOISE_PER_TOKEN_BYTES`).
        let raw_video = if self.transformer_variant.is_some() && self.decoder.is_some() {
            self.derive_video_phase_estimates_raw(AnchorDeriveRequest {
                width: request.width,
                height: request.height,
                frames: request.frames,
                deferred_materialization: self.load_shape
                    == AnchorLoadShape::DeferredMaterialization,
                transformer_windowed: self.measured_regime.transformer_windowed,
                decode_tiled: self.measured_regime.decode_tiled,
            })
        } else {
            None
        };

        let base_conditioning = raw_video
            .filter(|raw| raw.conditioning.anchored)
            .and_then(|raw| positive(raw.conditioning.bytes))
            .unwrap_or(self.phase_active_peak_bytes.conditioning);
        let conditioning = base_conditioning
            .saturating_add(mode_extra_bytes)
            .saturating_add(mode_activation_bytes);
        let bounded_denoise = apply_delta(self.phase_active_peak_bytes.denoise, req_den, anc_den);
        let base_denoise = if let Some(raw) = raw_video {
            if raw.denoise.anchored {
                positive(raw.denoise.bytes).unwrap_or(bounded_denoise)
            } else {
                // Windowed LTX-2.5 anchor: preserve exact measured peak at anchor geometry and
                // scale token workspace with the established `DENOISE_PER_TOKEN_BYTES` slope.
                let anchor_tokens = latent_tokens(
                    self.geometry.width,
                    self.geometry.height,
                    self.geometry.frames,
                );
                let req_tokens = latent_tokens(request.width, request.height, request.frames);
                positive(
                    i128::from(self.phase_active_peak_bytes.denoise)
                        + DENOISE_PER_TOKEN_BYTES * (req_tokens - anchor_tokens),
                )
                .unwrap_or(bounded_denoise)
            }
        } else if self.model_id == "scail2_14b" && self.backend == AnchorBackend::Candle {
            self.streamed_block_denoise_peak(request.width, request.height, request.frames)?
        } else {
            bounded_denoise
        };
        let denoise = base_denoise.saturating_add(request.overlay_bytes);
        let bounded_decode = apply_delta(self.phase_active_peak_bytes.decode, req_dec, anc_dec);
        let decode = if let Some(raw) = raw_video.filter(|raw| raw.decode.anchored) {
            positive(raw.decode.bytes).unwrap_or(bounded_decode)
        } else if self.measured_regime.decode_tiled {
            bounded_decode
        } else if let Some(components) = self.component_bytes {
            let resident_dec = if self.measured_regime.staged {
                i128::from(components.decoder)
            } else {
                i128::from(components.total())
            };
            let req_vol =
                i128::from(request.width) * i128::from(request.height) * i128::from(request.frames);
            let anc_vol = i128::from(self.geometry.width)
                * i128::from(self.geometry.height)
                * i128::from(self.geometry.frames);
            Self::scale_untiled_decode_phase(
                self.phase_active_peak_bytes.decode,
                resident_dec,
                req_vol,
                anc_vol,
                1,
            )
            .unwrap_or(bounded_decode)
        } else {
            bounded_decode
        };

        Some(AnchorDerivedPhases {
            conditioning,
            denoise,
            decode,
        })
    }

    /// Denoise peak while one transformer block at a time is on the device. Almost all of it is
    /// working memory, which grows with the latent volume; the token and latent buffers alone price
    /// SCAIL-2 at 1280x704 near 22 GiB against 31.9 GiB measured. The peak moved by 5% between
    /// steps of that one render, so a scaled figure carries [`STREAMED_DENOISE_STEP_SPREAD`].
    fn streamed_block_denoise_peak(&self, width: u32, height: u32, frames: u32) -> Option<u64> {
        let blocks = self
            .resolved_architecture_facts()
            .and_then(|facts| facts.transformer_blocks)
            .filter(|blocks| *blocks > 0)?;
        let block_bytes = self.resolved_component_bytes()?.transformer / u64::from(blocks);
        let growth = self.video_working_set_growth(width, height, frames);
        let peak = Self::scale_video_working_set(
            self.phase_active_peak_bytes.denoise,
            block_bytes,
            growth,
        )?;
        if growth.0 <= growth.1 {
            return Some(peak);
        }
        widened_by(i128::from(peak), STREAMED_DENOISE_STEP_SPREAD)
    }

    /// How much larger the request's working memory is than this video anchor's, as `(request,
    /// anchor)` latent volumes. Each axis is floored at the anchor's own: nothing measured says how
    /// much memory a smaller canvas or a shorter clip gives back.
    fn video_working_set_growth(&self, width: u32, height: u32, frames: u32) -> (i128, i128) {
        let temporal = self
            .resolved_architecture_facts()
            .and_then(|facts| facts.vae_temporal_scale)
            .unwrap_or(4)
            .max(1);
        let latent_frames =
            |frames: u32| i128::from(1 + frames.saturating_sub(1).div_ceil(temporal));
        let area = |width: u32, height: u32| i128::from(width) * i128::from(height);
        let anchor_area = area(self.geometry.width, self.geometry.height);
        let anchor_frames = latent_frames(self.geometry.frames);
        (
            area(width, height).max(anchor_area) * latent_frames(frames).max(anchor_frames),
            anchor_area * anchor_frames,
        )
    }

    /// `fixed` weights plus the rest of `peak` scaled by the working-set growth. Returns the
    /// measured peak itself when the request is no larger than the anchor.
    fn scale_video_working_set(peak: u64, fixed: u64, growth: (i128, i128)) -> Option<u64> {
        let (request, anchor) = growth;
        if request <= anchor {
            return Some(peak);
        }
        let working_set = i128::from(peak.checked_sub(fixed).filter(|bytes| *bytes > 0)?);
        let scaled = i128::from(fixed) + scale_up(working_set, request, anchor);
        widened_by(scaled, VIDEO_WORKING_SET_SCALING_SPREAD)
    }

    /// Peak of the fully resident composition at the request size, from this measured resident
    /// video anchor: held weights stay fixed and the rest grows with the latent volume. `None` for
    /// a route whose held weights are not recorded. Checked against two real SCAIL-2 renders at
    /// 1280x704.
    pub fn scale_resident_video_peak(&self, width: u32, height: u32, frames: u32) -> Option<u64> {
        let regime = self.measured_regime;
        if self.geometry.frames <= 1
            || width == 0
            || height == 0
            || frames == 0
            || regime.staged
            || regime.decode_tiled
            || regime.attention_chunked
            || regime.transformer_windowed
        {
            return None;
        }
        let held_weights = match (self.model_id.as_str(), self.backend, self.tier.as_str()) {
            ("scail2_14b", AnchorBackend::Candle, "bf16") => SCAIL2_CANDLE_BF16_HELD_WEIGHT_BYTES,
            _ => return None,
        };
        Self::scale_video_working_set(
            self.measured_peak_bytes(),
            held_weights,
            self.video_working_set_growth(width, height, frames),
        )
    }

    /// D5 interim image minimum from a single derivable resident or Candle lane-default staged
    /// anchor when no measured optimized anchor exists yet (`SW-7418`, `D5`, `AC2`).
    ///
    /// Refuses underived anchors (`underived_reason.is_some()`). Runs the exact single-anchor
    /// image law ([`Self::derive_phase_peaks`]) first; when a cold-load MLX resident capture
    /// progressively materialized weights phase-by-phase (so conditioning saw only the text encoder
    /// rather than the full resident set), decomposes each phase against its progressively
    /// resident components and applies the same bounded-rung reductions.
    pub fn derive_d5_interim_image_minimum(
        &self,
        request: &OptimizedImageScaleRequest,
        components: ComponentBytes,
        facts: ArchitectureFacts,
    ) -> Option<AnchorDerivedPhases> {
        if self.underived_reason.is_some()
            || self.geometry.frames != 1
            || self.transformer_variant.is_some()
            || self.decoder.is_some()
            || request.width == 0
            || request.height == 0
        {
            return None;
        }
        let batch = request.batch.max(1);
        let regime = self.optimized_request_regime();
        let mut derive_req = ImageDeriveRequest::new(request.width, request.height, regime);
        derive_req.batch = batch;
        derive_req.conditioning_tokens = request.conditioning_tokens;

        let base_phases = self.derive_d5_progressive_image_peaks(&derive_req, components, facts)?;

        // Add cross-mode component bytes + reference activations + overlay bytes.
        let (req_w, req_h) = inference_canvas(&self.provider, request.width, request.height);
        let req_pixels = u128::from(req_w) * u128::from(req_h);
        let vae_scale = u128::from(facts.vae_spatial_scale.unwrap_or(8).max(1));
        let patch = u128::from(facts.patch_size.unwrap_or(2).max(1));
        let latent_channels = u128::from(facts.latent_channels.unwrap_or(16).max(1));
        let dtype_bytes = u128::from(facts.activation_dtype_width.unwrap_or(2).max(1));
        let hidden_dim = u128::from(facts.attention_heads.unwrap_or(32).max(1))
            * u128::from(facts.head_dim.unwrap_or(128).max(1));
        let vae_area = vae_scale * vae_scale;
        let token_area = vae_area * patch * patch;
        let latent_bytes = |px: u128| px.div_ceil(vae_area) * latent_channels * dtype_bytes;
        let token_bytes = |px: u128| px.div_ceil(token_area) * hidden_dim * dtype_bytes;
        let ref_vision_bytes = |px: u128| px.div_ceil(14 * 14) * hidden_dim * dtype_bytes;

        let extra_refs = request.reference_count.saturating_sub(self.reference_count);
        let ref_cond_extra: u64 = if !request.reference_sizes.is_empty() {
            let sum: u128 = request
                .reference_sizes
                .iter()
                .map(|&(w, h)| {
                    let (cw, ch) = inference_canvas(&self.provider, w.max(1), h.max(1));
                    ref_vision_bytes(u128::from(cw) * u128::from(ch))
                })
                .sum();
            u64::try_from(sum).unwrap_or(u64::MAX)
        } else {
            u64::try_from(u128::from(extra_refs) * ref_vision_bytes(req_pixels)).unwrap_or(u64::MAX)
        };
        let ref_den_extra: u64 = if !request.reference_sizes.is_empty() {
            let sum: u128 = request
                .reference_sizes
                .iter()
                .map(|&(w, h)| {
                    let (cw, ch) = inference_canvas(&self.provider, w.max(1), h.max(1));
                    let px = u128::from(cw) * u128::from(ch);
                    latent_bytes(px) + token_bytes(px)
                })
                .sum();
            u64::try_from(sum).unwrap_or(u64::MAX)
        } else {
            u64::try_from(
                u128::from(extra_refs) * (latent_bytes(req_pixels) + token_bytes(req_pixels)),
            )
            .unwrap_or(u64::MAX)
        };
        let mode_extra = request
            .mode
            .as_deref()
            .map_or(0, |m| self.mode_component_bytes_for(m));
        let mode_act = if mode_extra > 0 {
            u64::try_from(latent_bytes(req_pixels)).unwrap_or(u64::MAX)
        } else {
            0
        };

        Some(AnchorDerivedPhases {
            conditioning: base_phases
                .conditioning
                .saturating_add(mode_extra)
                .saturating_add(mode_act)
                .saturating_add(ref_cond_extra),
            denoise: base_phases
                .denoise
                .saturating_add(ref_den_extra)
                .saturating_add(request.overlay_bytes),
            decode: base_phases.decode,
        })
    }

    /// Progressive-materialization fallback for [`Self::derive_d5_interim_image_minimum`] when a
    /// cold-load anchor materialized components phase-by-phase (e.g. MLX resident captures where
    /// conditioning saw only the text encoder before denoise materialized the transformer).
    fn derive_d5_progressive_image_peaks(
        &self,
        request: &ImageDeriveRequest,
        components: ComponentBytes,
        facts: ArchitectureFacts,
    ) -> Option<AnchorDerivedPhases> {
        let (anchor_width, anchor_height) =
            inference_canvas(&self.provider, self.geometry.width, self.geometry.height);
        let (request_width, request_height) =
            inference_canvas(&self.provider, request.width, request.height);
        let regime = request.regime;
        let measured = self.measured_regime;
        if (measured.decode_tiled && regime.decode_tile.is_none())
            || (measured.attention_chunked && regime.attention_chunk_scores.is_none())
            || (measured.transformer_windowed && regime.transformer_window.is_none())
        {
            return None;
        }

        let conditioning = i128::from(components.conditioning);
        let transformer = i128::from(components.transformer);
        let decoder = i128::from(components.decoder);
        let everything = conditioning + transformer + decoder;

        let peaks = self.phase_active_peak_bytes;
        let (cond_base, den_base, dec_base) = if measured.staged {
            (conditioning, transformer, decoder)
        } else {
            let cond_base = if i128::from(peaks.conditioning) >= everything {
                everything
            } else {
                conditioning
            };
            let den_base = if i128::from(peaks.denoise) >= everything {
                everything
            } else if i128::from(peaks.denoise) >= conditioning + transformer {
                conditioning + transformer
            } else {
                transformer
            };
            let dec_base = if i128::from(peaks.decode) >= everything {
                everything
            } else {
                decoder
            };
            (cond_base, den_base, dec_base)
        };
        let cond_residue = (i128::from(peaks.conditioning) - cond_base).max(0);
        let den_residue = (i128::from(peaks.denoise) - den_base).max(0);
        let dec_residue = (i128::from(peaks.decode) - dec_base).max(0);

        let batch = i128::from(request.batch.max(1));
        let anchor_pixels = i128::from(anchor_width) * i128::from(anchor_height);
        let request_pixels = i128::from(request_width) * i128::from(request_height);
        let default_tokens = i128::from(DEFAULT_CONDITIONING_TOKENS);
        let conditioning_tokens = i128::from(
            request
                .conditioning_tokens
                .unwrap_or(DEFAULT_CONDITIONING_TOKENS),
        )
        .max(default_tokens);
        let token_stride = match (facts.vae_spatial_scale, facts.patch_size) {
            (Some(scale), Some(patch)) if scale > 0 && patch > 0 => {
                Some(i128::from(scale) * i128::from(patch))
            }
            _ => None,
        };
        let tokens = |width: u32, height: u32, cond_tok: i128| {
            token_stride.map(|stride| {
                div_ceil_i128(i128::from(width), stride) * div_ceil_i128(i128::from(height), stride)
                    + cond_tok
            })
        };
        let anchor_tokens = tokens(anchor_width, anchor_height, default_tokens);
        let request_tokens = tokens(request_width, request_height, conditioning_tokens);
        let (linear_num, linear_den) = match (request_tokens, anchor_tokens) {
            (Some(rt), Some(at)) if at > 0 => (rt * batch, at),
            _ => (request_pixels * batch, anchor_pixels),
        };

        let windowed_transformer = i128::from(windowed_transformer_bytes(
            components.transformer,
            regime.transformer_window,
            facts.transformer_blocks,
        ));
        let dit_drop = transformer - windowed_transformer;
        let (request_cond, request_den, request_dec) = if regime.staged {
            (conditioning, windowed_transformer, decoder)
        } else {
            // Progressive fallback: never re-add components that were not subtracted from `peaks`.
            (
                if cond_base == everything {
                    (cond_base - dit_drop).max(0)
                } else {
                    cond_base
                },
                (den_base - dit_drop).max(0),
                if dec_base == everything {
                    (dec_base - dit_drop).max(0)
                } else {
                    dec_base
                },
            )
        };

        let cond_activation = scale_up(cond_residue * batch, conditioning_tokens, default_tokens);

        let score_bytes = |width: u32, height: u32, cond_tok: i128, b: i128| {
            let heads = i128::from(facts.attention_heads?);
            let element = i128::from(facts.activation_dtype_width?);
            let tok = tokens(width, height, cond_tok)?;
            Some(heads * tok * tok * element * b)
        };
        let den_activation = match score_bytes(anchor_width, anchor_height, default_tokens, 1) {
            Some(_) if measured.attention_chunked => scale_up(den_residue, linear_num, linear_den),
            Some(anchor_scores) => {
                let observed_scores = anchor_scores.min(den_residue);
                let non_score = den_residue - observed_scores;
                let unchunked_scores =
                    score_bytes(request_width, request_height, conditioning_tokens, batch)?;
                let scaled_scores = scale_up(observed_scores, unchunked_scores, anchor_scores);
                let score_term = match regime.attention_chunk_scores {
                    Some(chunk) => (i128::from(chunk)
                        * i128::from(facts.activation_dtype_width.unwrap_or(1)))
                    .min(scaled_scores),
                    None => scaled_scores,
                };
                scale_up(non_score, linear_num, linear_den) + score_term
            }
            None => {
                let quadratic_num = request_pixels * request_pixels * batch;
                let quadratic_den = anchor_pixels * anchor_pixels;
                let linear = scale_up(den_residue, request_pixels * batch, anchor_pixels);
                let quadratic = scale_up(den_residue, quadratic_num, quadratic_den);
                linear.max(quadratic)
            }
        };

        let mut dec_scaled = scale_up(dec_residue, request_pixels * batch, anchor_pixels);
        if let (Some(tile), false) = (regime.decode_tile, measured.decode_tiled) {
            if let Some(element) = facts.activation_dtype_width.filter(|width| *width > 0) {
                let floor =
                    (request_pixels * (3 * batch * i128::from(element) + 4)).min(dec_scaled);
                let chunk = tile.chunk_pixels(request_width)?.min(request_pixels);
                dec_scaled = floor + scale_up(dec_scaled - floor, chunk, request_pixels);
            }
        }

        Some(AnchorDerivedPhases {
            conditioning: positive(request_cond + cond_activation)?,
            denoise: positive(request_den + den_activation)?,
            decode: positive(request_dec + dec_scaled)?,
        })
    }

    /// D5 interim video minimum from a single derivable video anchor (`SW-7418`, `D5`, `AC2`).
    pub fn derive_d5_interim_video_minimum(
        &self,
        width: u32,
        height: u32,
        frames: u32,
        mode: Option<&str>,
        overlay_bytes: u64,
    ) -> Option<AnchorDerivedPhases> {
        if self.underived_reason.is_some() || self.geometry.frames <= 1 {
            return None;
        }
        let phases = self.derive_video_phase_peaks(AnchorDeriveRequest {
            width,
            height,
            frames,
            decode_tiled: true,
            transformer_windowed: true,
            deferred_materialization: true,
        })?;
        let mode_extra = mode.map_or(0, |m| self.mode_component_bytes_for(m));
        Some(AnchorDerivedPhases {
            conditioning: phases.conditioning.saturating_add(mode_extra),
            denoise: phases.denoise.saturating_add(overlay_bytes),
            decode: phases.decode,
        })
    }
}

/// Request geometry and mode for scaling a measured optimized image anchor (`SW-7417`, `SW-7418`,
/// `E2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptimizedImageScaleRequest {
    pub width: u32,
    pub height: u32,
    pub batch: u32,
    pub reference_count: u32,
    /// Optional explicit `(width, height)` per reference image when known.
    pub reference_sizes: Vec<(u32, u32)>,
    /// Optional explicit conditioning token count (defaults to [`DEFAULT_CONDITIONING_TOKENS`]).
    pub conditioning_tokens: Option<u32>,
    /// Recorded byte size of requested overlays (LoRAs, control weights, IP-Adapter).
    pub overlay_bytes: u64,
    /// Optional target job mode (e.g. `"edit_image"`). When `Some` and distinct from the anchor's
    /// mode, adds mode-only component bytes and activations (`E2`).
    pub mode: Option<String>,
}

impl OptimizedImageScaleRequest {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            batch: 1,
            reference_count: 0,
            reference_sizes: Vec::new(),
            conditioning_tokens: None,
            overlay_bytes: 0,
            mode: None,
        }
    }
}

/// Request geometry and mode for scaling a measured optimized video anchor (`SW-7418`, `E2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptimizedVideoScaleRequest {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub overlay_bytes: u64,
    pub mode: Option<String>,
}

impl OptimizedVideoScaleRequest {
    pub fn new(width: u32, height: u32, frames: u32) -> Self {
        Self {
            width,
            height,
            frames,
            overlay_bytes: 0,
            mode: None,
        }
    }
}

/// Default REPA teacher overhead in bytes (`4 GiB`, matching `REPA_EXTRA_FLOOR_GIB = 4` in
/// `sceneworks-options/src/training_validation/iris/curricula.rs`) used when a
/// [`TrainingMemoryAnchor`] omits an explicit `repa_teacher_bytes` measurement.
pub const DEFAULT_TRAINING_REPA_TEACHER_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Training regime axis of a [`TrainingMemoryAnchor`] (`SW-7422` / `MMA-6`, `E2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingAnchorMode {
    /// Frozen-base adapter training (LoRA / LoKr).
    Adapter,
    /// Full fine-tune without full activation/gradient checkpointing.
    Full,
    /// Full fine-tune with full activation/gradient checkpointing.
    FullCheckpointed,
    /// ControlNet branch training (e.g. `krea_control`).
    ControlNet,
}

impl TrainingAnchorMode {
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Adapter => "adapter",
            Self::Full => "full",
            Self::FullCheckpointed => "full_ac",
            Self::ControlNet => "control",
        }
    }
}

/// One measured training anchor row (`SW-7422` / `MMA-6`, `E1`, `E2`, `E7`).
///
/// Captures a single-rank, teacher-free peak memory measurement of a training cell at its anchor
/// geometry (`anchor_width x anchor_height x anchor_batch_size`, plus `anchor_rank` for adapters),
/// along with the geometry-dependent activation share and per-rank trainable/optimizer state share
/// needed by [`Self::scale_training_peak`] to scale to any request geometry without reading model
/// files on disk.
///
/// Runtime lookups NEVER consult loader-closure digests or currency (`E7`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TrainingMemoryAnchor {
    pub id: String,
    /// Catalog base model id (e.g. `"z_image_turbo"`, `"sdxl"`, `"iris_3b"`, `"krea_2_raw"`).
    pub model_id: String,
    /// Optional training kernel id when one base model hosts multiple distinct trainers
    /// (e.g. `"krea_control"` vs `"krea_lora"`, `"qwen_image_2_1_edit_lora"` vs
    /// `"qwen_image_2_1_lora"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
    pub backend: AnchorBackend,
    /// Optional base weight tier for multi-tier trainers (e.g. `"q4"`, `"q8"`, `"bf16"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    pub mode: TrainingAnchorMode,
    pub anchor_role: AnchorRole,
    /// Whether activation/gradient checkpointing was engaged during the anchor capture.
    #[serde(default)]
    pub gradient_checkpointing: bool,
    pub anchor_width: u32,
    pub anchor_height: u32,
    pub anchor_batch_size: u32,
    /// Adapter rank at anchor capture (`Some` for `Adapter`, `None` for full/ControlNet).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_rank: Option<u32>,
    /// Measured single-rank, teacher-free peak memory in bytes at anchor geometry.
    pub peak_bytes: u64,
    /// Geometry-dependent activation bytes at `(anchor_width * anchor_height * anchor_batch_size)`.
    /// Scales linearly with `pixels * batch`. When `0` and [`Self::architecture_facts`] is present,
    /// derived from architecture facts.
    #[serde(default)]
    pub activation_bytes_at_anchor: u64,
    /// Trainable parameter + gradient + optimizer-state bytes per adapter rank unit (`Adapter`
    /// mode). Scales linearly with requested `rank`.
    #[serde(default)]
    pub trainable_state_bytes_per_rank: u64,
    /// Measured REPA teacher + projector + teacher activation overhead (added once per device when
    /// REPA is enabled). Falls back to [`DEFAULT_TRAINING_REPA_TEACHER_BYTES`] when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repa_teacher_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture_facts: Option<ArchitectureFacts>,
    /// Advisory capture provenance (never checked for currency at runtime per `E7`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<AnchorSource>,
}

/// Lookup key for [`MemoryAnchorStore::training_anchors_for`] (`SW-7422`, `E1`, `E2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrainingAnchorKey<'a> {
    pub model_id: &'a str,
    pub backend: AnchorBackend,
    pub mode: TrainingAnchorMode,
    pub kernel: Option<&'a str>,
    pub tier: Option<&'a str>,
}

impl<'a> TrainingAnchorKey<'a> {
    pub const fn new(model_id: &'a str, backend: AnchorBackend, mode: TrainingAnchorMode) -> Self {
        Self {
            model_id,
            backend,
            mode,
            kernel: None,
            tier: None,
        }
    }

    pub const fn with_kernel(mut self, kernel: &'a str) -> Self {
        self.kernel = Some(kernel);
        self
    }

    pub const fn with_tier(mut self, tier: &'a str) -> Self {
        self.tier = Some(tier);
        self
    }
}

/// Resident, optimized, and optional interim training anchors for one training cell (`E1`, `D5`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainingAnchorPair<'a> {
    pub resident: Option<&'a TrainingMemoryAnchor>,
    pub optimized: Option<&'a TrainingMemoryAnchor>,
    pub interim_source: Option<&'a TrainingMemoryAnchor>,
}

/// Request geometry for scaling a [`TrainingMemoryAnchor`] (`SW-7422` / `MMA-6`, `E2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimizedTrainingScaleRequest {
    pub width: u32,
    pub height: u32,
    pub batch_size: u32,
    pub rank: Option<u32>,
    /// Number of training ranks sharing the busiest device (`ceil(world_size / visible_devices)`).
    pub ranks_per_device: u32,
    /// Whether REPA (frozen DINOv2 teacher + projector) is enabled.
    pub repa_enabled: bool,
}

impl OptimizedTrainingScaleRequest {
    pub const fn new(width: u32, height: u32, batch_size: u32) -> Self {
        Self {
            width,
            height,
            batch_size,
            rank: None,
            ranks_per_device: 1,
            repa_enabled: false,
        }
    }

    pub const fn with_rank(mut self, rank: u32) -> Self {
        self.rank = Some(rank);
        self
    }

    pub const fn with_ranks_per_device(mut self, ranks_per_device: u32) -> Self {
        self.ranks_per_device = ranks_per_device;
        self
    }

    pub const fn with_repa(mut self, repa_enabled: bool) -> Self {
        self.repa_enabled = repa_enabled;
        self
    }

    /// Whether this request matches `anchor`'s captured geometry, batch, rank, single-rank, and
    /// teacher-free coordinates exactly (yielding `EvidenceBasis::Measured` for an optimized
    /// anchor).
    pub fn is_exact_match_for(&self, anchor: &TrainingMemoryAnchor) -> bool {
        let same_pixels = self.width == anchor.anchor_width && self.height == anchor.anchor_height;
        let same_batch = self.batch_size.max(1) == anchor.anchor_batch_size.max(1);
        let same_rank = match anchor.mode {
            TrainingAnchorMode::Adapter => match (self.rank, anchor.anchor_rank) {
                (Some(r), Some(a)) => r.max(1) == a.max(1),
                (Some(r), None) if anchor.trainable_state_bytes_per_rank > 0 => r.max(1) == 16,
                (None, _) | (_, None) => true,
            },
            TrainingAnchorMode::Full
            | TrainingAnchorMode::FullCheckpointed
            | TrainingAnchorMode::ControlNet => true,
        };
        same_pixels
            && same_batch
            && same_rank
            && self.ranks_per_device.max(1) == 1
            && !self.repa_enabled
    }
}

impl TrainingMemoryAnchor {
    /// Fallback activation bytes at the anchor geometry derived from `architecture_facts` when
    /// `activation_bytes_at_anchor` is zero.
    fn effective_anchor_activation_bytes(&self) -> u128 {
        if self.activation_bytes_at_anchor > 0 {
            return u128::from(self.activation_bytes_at_anchor);
        }
        let Some(facts) = self.architecture_facts else {
            return 0;
        };
        let vae_scale = u128::from(facts.vae_spatial_scale.unwrap_or(8).max(1));
        let patch = u128::from(facts.patch_size.unwrap_or(2).max(1));
        let dtype_bytes = u128::from(facts.activation_dtype_width.unwrap_or(2).max(1));
        let hidden_dim = u128::from(facts.attention_heads.unwrap_or(32).max(1))
            * u128::from(facts.head_dim.unwrap_or(128).max(1));
        let blocks = u128::from(facts.transformer_blocks.unwrap_or(24).max(1));
        let retained_blocks = if self.gradient_checkpointing {
            1
        } else {
            blocks
        };
        let token_area = vae_scale * vae_scale * patch * patch;
        let pixels = u128::from(self.anchor_width) * u128::from(self.anchor_height);
        let batch = u128::from(self.anchor_batch_size.max(1));
        let tokens = pixels.div_ceil(token_area);
        // Forward + backward retained hidden stream per retained block (4x hidden_dim per token).
        let est = batch * tokens * hidden_dim * dtype_bytes * 4 * retained_blocks;
        est.min(u128::from(self.peak_bytes))
    }

    /// Scale a training anchor peak to `request`'s geometry (`SW-7422` / `MMA-6`, `E2`):
    /// - Activations scale linearly with `pixels * batch`.
    /// - Trainable parameter & optimizer state scales linearly with `rank` (in `Adapter` mode).
    /// - Per-rank scaled peak multiplies by `ranks_per_device` (ranks sharing the busiest device).
    /// - REPA teacher overhead is added once when `request.repa_enabled` is true.
    ///
    /// Scaling a request back to the anchor's own geometry (`width == anchor_width`,
    /// `height == anchor_height`, `batch_size == anchor_batch_size`, `rank == anchor_rank`,
    /// `ranks_per_device == 1`, `repa_enabled == false`) returns `self.peak_bytes` exactly.
    pub fn scale_training_peak(&self, request: &OptimizedTrainingScaleRequest) -> Option<u64> {
        if self.peak_bytes == 0
            || self.anchor_width == 0
            || self.anchor_height == 0
            || self.anchor_batch_size == 0
            || request.width == 0
            || request.height == 0
            || request.batch_size == 0
            || request.ranks_per_device == 0
        {
            return None;
        }
        let anc_area_batch = u128::from(self.anchor_width)
            .checked_mul(u128::from(self.anchor_height))?
            .checked_mul(u128::from(self.anchor_batch_size))?;
        let req_area_batch = u128::from(request.width)
            .checked_mul(u128::from(request.height))?
            .checked_mul(u128::from(request.batch_size))?;

        let peak = u128::from(self.peak_bytes);
        let anc_act = self.effective_anchor_activation_bytes().min(peak);
        let req_act = if req_area_batch == anc_area_batch {
            anc_act
        } else {
            anc_act
                .saturating_mul(req_area_batch)
                .div_ceil(anc_area_batch)
        };

        let (anc_opt, req_opt) = if self.mode == TrainingAnchorMode::Adapter
            && self.trainable_state_bytes_per_rank > 0
        {
            let anc_rank = u128::from(self.anchor_rank.unwrap_or(16).max(1));
            let req_rank = u128::from(request.rank.unwrap_or(anc_rank as u32).max(1));
            let per_rank_state = u128::from(self.trainable_state_bytes_per_rank);
            (
                anc_rank.saturating_mul(per_rank_state),
                req_rank.saturating_mul(per_rank_state),
            )
        } else {
            (0, 0)
        };

        let anc_var = anc_act.saturating_add(anc_opt);
        let req_var = req_act.saturating_add(req_opt);
        let fixed_floor = peak.saturating_sub(anc_var);
        let per_rank = if req_var >= anc_var {
            peak.saturating_add(req_var - anc_var)
        } else {
            peak.saturating_sub(anc_var - req_var).max(fixed_floor)
        };

        let per_device = per_rank.saturating_mul(u128::from(request.ranks_per_device));
        let teacher = if request.repa_enabled {
            u128::from(
                self.repa_teacher_bytes
                    .unwrap_or(DEFAULT_TRAINING_REPA_TEACHER_BYTES),
            )
        } else {
            0
        };
        let total = per_device.saturating_add(teacher);
        Some(u64::try_from(total).unwrap_or(u64::MAX))
    }
}

fn validate_training_anchors(store: &MemoryAnchorStore) -> Result<(), String> {
    let mut seen_ids = std::collections::BTreeSet::new();
    let mut seen_keys = std::collections::BTreeMap::new();
    for anchor in &store.training_anchors {
        if anchor.id.trim().is_empty() {
            return Err("training memory anchor has an empty id".into());
        }
        if !seen_ids.insert(anchor.id.as_str()) {
            return Err(format!("duplicate training memory anchor id {}", anchor.id));
        }
        if anchor.model_id.trim().is_empty() {
            return Err(format!(
                "training memory anchor {} has an empty modelId",
                anchor.id
            ));
        }
        if anchor.anchor_width == 0
            || anchor.anchor_height == 0
            || anchor.anchor_batch_size == 0
            || anchor.peak_bytes == 0
        {
            return Err(format!(
                "training memory anchor {} must have positive width, height, batch size, and peakBytes",
                anchor.id
            ));
        }
        if anchor.activation_bytes_at_anchor > anchor.peak_bytes {
            return Err(format!(
                "training memory anchor {} has activationBytesAtAnchor ({}) > peakBytes ({})",
                anchor.id, anchor.activation_bytes_at_anchor, anchor.peak_bytes
            ));
        }
        let identity = (
            anchor.model_id.as_str(),
            anchor.backend,
            anchor.mode,
            anchor.kernel.as_deref(),
            anchor.tier.as_deref(),
            anchor.anchor_role,
        );
        if let Some(previous) = seen_keys.insert(identity, anchor.id.as_str()) {
            return Err(format!(
                "duplicate training memory anchor for ({}, {}, {}, {:?}, {:?}, {}): {} and {}",
                anchor.model_id,
                anchor.backend.as_key(),
                anchor.mode.as_key(),
                anchor.kernel,
                anchor.tier,
                anchor.anchor_role.as_key(),
                previous,
                anchor.id
            ));
        }
    }
    Ok(())
}

impl MemoryAnchorStore {
    /// Two-anchor lookup for one training cell (`SW-7422` / `MMA-6`, `E1`, `E2`, `E7`).
    ///
    /// Matches `(model_id, backend, mode)`, preferring exact `kernel` and `tier` matches over
    /// kernel-agnostic / tier-agnostic anchors, and NEVER consults loader-closure currency (`E7`).
    pub fn training_anchors_for(&self, key: &TrainingAnchorKey<'_>) -> TrainingAnchorPair<'_> {
        let base_match = |anchor: &TrainingMemoryAnchor| {
            anchor.model_id == key.model_id
                && anchor.backend == key.backend
                && anchor.mode == key.mode
        };
        let kernel_specificity = |anchor: &TrainingMemoryAnchor| -> Option<u8> {
            match (key.kernel, anchor.kernel.as_deref()) {
                (Some(req_k), Some(anc_k)) if req_k == anc_k => Some(2),
                (_, None) => Some(1),
                _ => None,
            }
        };
        let tier_specificity = |anchor: &TrainingMemoryAnchor| -> Option<u8> {
            match (key.tier, anchor.tier.as_deref()) {
                (Some(req_t), Some(anc_t)) if req_t == anc_t => Some(2),
                (_, None) => Some(1),
                _ => None,
            }
        };
        let best_matching = |role_pred: fn(AnchorRole) -> bool| -> Option<&TrainingMemoryAnchor> {
            self.training_anchors
                .iter()
                .filter(|anchor| base_match(anchor) && role_pred(anchor.anchor_role))
                .filter_map(|anchor| {
                    let ks = kernel_specificity(anchor)?;
                    let ts = tier_specificity(anchor)?;
                    Some(((ks, ts), anchor))
                })
                .max_by_key(|(score, _)| *score)
                .map(|(_, anchor)| anchor)
        };
        TrainingAnchorPair {
            resident: best_matching(AnchorRole::is_resident),
            optimized: best_matching(AnchorRole::is_optimized),
            interim_source: best_matching(|role| role == AnchorRole::Interim),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// LLM / VLM anchor kind and optimized-anchor scaling rule (`SW-7421` / `MMA-5`, `E1`, `E2`).
// ---------------------------------------------------------------------------------------------

const fn default_llm_anchor_batch() -> u32 {
    1
}

/// Measured request geometry of one LLM / VLM anchor capture (`SW-7421` / `MMA-5`, `E2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LlmVlmAnchorGeometry {
    /// Prompt tokens measured in the anchor capture.
    pub prompt_tokens: u32,
    /// Generated output tokens measured in the anchor capture.
    pub output_tokens: u32,
    /// Vision encoder image tokens measured in the anchor capture (`0` for text-only LLMs).
    #[serde(default)]
    pub image_tokens: u32,
    /// Concurrent sequence batch size measured in the anchor capture (`>= 1`).
    #[serde(default = "default_llm_anchor_batch")]
    pub batch: u32,
}

impl LlmVlmAnchorGeometry {
    pub const fn new(
        prompt_tokens: u32,
        output_tokens: u32,
        image_tokens: u32,
        batch: u32,
    ) -> Self {
        Self {
            prompt_tokens,
            output_tokens,
            image_tokens,
            batch,
        }
    }

    pub const fn total_tokens(self) -> u32 {
        self.prompt_tokens.saturating_add(self.output_tokens)
    }
}

/// Architecture facts carried by an [`LlmVlmAnchor`] so admission scales KV cache and vision
/// encoder activations to request geometry without reading model files on disk (`E1`, `E2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LlmVlmArchitectureFacts {
    /// Total decoder layer count.
    pub num_layers: u32,
    /// Optional count of full-attention layers carrying a growing KV cache for hybrid
    /// linear/recurrent-attention architectures (e.g. Qwen3.8-27B Gated DeltaNet has 64 total
    /// layers, of which 16 carry a token-growing KV cache while the remaining 48 hold fixed-size
    /// recurrent state). Defaults to [`Self::num_layers`] when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_kv_layers: Option<u32>,
    /// Key/value heads per layer (GQA / MQA / MHA).
    pub num_kv_heads: u32,
    /// Per-head width.
    pub head_dim: u32,
    /// Bytes per KV cache element (e.g. `2` for bf16/fp16, `1` for fp8/q8).
    pub kv_dtype_bytes: u32,
    /// Optional hidden size for vision-projector activation scaling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_size: Option<u32>,
    /// Optional explicit vision encoder activation bytes per image token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_activation_bytes_per_token: Option<u64>,
}

impl LlmVlmArchitectureFacts {
    /// Exact KV-cache bytes per token (`2 * kv_layers * num_kv_heads * head_dim * kv_dtype_bytes`),
    /// counting both K and V tensors across the full-attention KV layers (`num_kv_layers`,
    /// defaulting to `num_layers` for pure-attention transformers) (`E2`).
    pub const fn kv_bytes_per_token(self) -> u64 {
        let kv_layers = match self.num_kv_layers {
            Some(layers) => layers,
            None => self.num_layers,
        };
        let bytes = 2u128
            * (kv_layers as u128)
            * (self.num_kv_heads as u128)
            * (self.head_dim as u128)
            * (self.kv_dtype_bytes as u128);
        if bytes > u64::MAX as u128 {
            u64::MAX
        } else {
            bytes as u64
        }
    }

    /// Vision encoder activation bytes per image token (`E2`).
    pub const fn vision_bytes_per_image_token(self) -> u64 {
        if let Some(explicit) = self.vision_activation_bytes_per_token {
            return explicit;
        }
        let hidden = match self.hidden_size {
            Some(h) if h > 0 => h as u128,
            _ => (self.num_kv_heads as u128) * (self.head_dim as u128),
        };
        let dtype = if self.kv_dtype_bytes > 2 {
            self.kv_dtype_bytes as u128
        } else {
            2u128
        };
        let bytes = 4u128 * hidden * dtype;
        if bytes > u64::MAX as u128 {
            u64::MAX
        } else {
            bytes as u64
        }
    }
}

/// Request geometry for scaling a measured optimized LLM / VLM anchor (`SW-7421` / `MMA-5`, `E2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimizedLlmVlmScaleRequest {
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    pub image_tokens: u32,
    pub batch: u32,
}

impl OptimizedLlmVlmScaleRequest {
    pub const fn new(
        prompt_tokens: u32,
        output_tokens: u32,
        image_tokens: u32,
        batch: u32,
    ) -> Self {
        Self {
            prompt_tokens,
            output_tokens,
            image_tokens,
            batch,
        }
    }

    pub const fn total_tokens(self) -> u32 {
        self.prompt_tokens.saturating_add(self.output_tokens)
    }
}

/// One measured resident or optimized anchor for an LLM / VLM model quant (`SW-7421` / `MMA-5`,
/// `E1`, `E2`, `E7`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LlmVlmAnchor {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_quant_id: Option<String>,
    pub model_id: String,
    pub backend: AnchorBackend,
    pub tier: String,
    pub anchor_role: AnchorRole,
    pub geometry: LlmVlmAnchorGeometry,
    pub architecture_facts: LlmVlmArchitectureFacts,
    /// Measured active peak memory bytes at [`Self::geometry`].
    pub peak_bytes: u64,
    /// Optional recorded resident weight bytes (fixed floor beneath KV and vision activation deltas).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_bytes: Option<u64>,
    /// Whether compressed KV cache (`KvCompressionPolicy::Qualified`) was engaged for this capture.
    #[serde(default)]
    pub kv_compression_engaged: bool,
    /// Whether an optional speculative block draft (or MTP head) was co-resident for this capture
    /// (`E11`: engaged in the resident anchor, left out of the optimized anchor).
    #[serde(default)]
    pub speculative_draft_engaged: bool,
    /// Optional capture/source metadata (never consulted for staleness/currency at runtime — `E7`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_capture: Option<String>,
}

impl LlmVlmAnchor {
    /// Scale a measured LLM / VLM anchor to the request geometry (`SW-7421` / `MMA-5`, `E2`).
    ///
    /// Bounded runtime terms (resident weights and fixed scratch) stay constant at the anchor's
    /// measured level. Geometry-dependent terms scale linearly:
    /// - KV cache: `batch * (prompt_tokens + output_tokens) * kv_bytes_per_token`
    /// - Vision encoder activation: `batch * image_tokens * vision_bytes_per_image_token`
    ///
    /// Exact anchor geometry `(prompt_tokens, output_tokens, image_tokens, batch)` yields zero
    /// delta and returns the anchor's exact measured [`Self::peak_bytes`].
    pub fn scale_optimized_peak(&self, request: &OptimizedLlmVlmScaleRequest) -> Option<u64> {
        if self.peak_bytes == 0 || self.geometry.batch == 0 || request.batch == 0 {
            return None;
        }
        let kv_per_tok = u128::from(self.architecture_facts.kv_bytes_per_token());
        let vis_per_tok = u128::from(self.architecture_facts.vision_bytes_per_image_token());

        let req_batch = u128::from(request.batch);
        let anc_batch = u128::from(self.geometry.batch);
        let req_tokens = u128::from(request.total_tokens());
        let anc_tokens = u128::from(self.geometry.total_tokens());

        let req_geo = req_batch
            .saturating_mul(req_tokens)
            .saturating_mul(kv_per_tok)
            .saturating_add(
                req_batch
                    .saturating_mul(u128::from(request.image_tokens))
                    .saturating_mul(vis_per_tok),
            );
        let anc_geo = anc_batch
            .saturating_mul(anc_tokens)
            .saturating_mul(kv_per_tok)
            .saturating_add(
                anc_batch
                    .saturating_mul(u128::from(self.geometry.image_tokens))
                    .saturating_mul(vis_per_tok),
            );

        let anchor_peak = u128::from(self.peak_bytes);
        let fixed_floor = self
            .weights_bytes
            .map(u128::from)
            .unwrap_or(0)
            .max(anchor_peak.saturating_sub(anc_geo));

        let scaled = if req_geo >= anc_geo {
            anchor_peak.saturating_add(req_geo - anc_geo)
        } else {
            anchor_peak
                .saturating_sub(anc_geo - req_geo)
                .max(fixed_floor)
        };
        Some(u64::try_from(scaled).unwrap_or(u64::MAX))
    }

    pub fn matches_anchor_geometry(&self, request: &OptimizedLlmVlmScaleRequest) -> bool {
        self.geometry.prompt_tokens == request.prompt_tokens
            && self.geometry.output_tokens == request.output_tokens
            && self.geometry.image_tokens == request.image_tokens
            && self.geometry.batch == request.batch
    }
}

/// Resident, optimized, and optional interim anchors for one LLM / VLM model quant (`E1`, `D5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlmVlmModelQuantAnchors<'a> {
    pub resident: Option<&'a LlmVlmAnchor>,
    pub optimized: Option<&'a LlmVlmAnchor>,
    pub interim_source: Option<&'a LlmVlmAnchor>,
}

impl MemoryAnchorStore {
    /// Two-anchor lookup for one LLM / VLM model quant (`SW-7421` / `MMA-5`, `E1`, `E7`).
    ///
    /// Never consults loader-closure digests or staleness (`E7`).
    pub fn llm_vlm_anchors_for_model_quant(
        &self,
        key: &ModelQuantKey<'_>,
    ) -> LlmVlmModelQuantAnchors<'_> {
        let matches = |anchor: &LlmVlmAnchor| {
            anchor.model_id == key.model_id
                && anchor.backend == key.backend
                && anchor.tier == key.tier
        };
        let optimized = self
            .llm_vlm_anchors
            .iter()
            .find(|anchor| matches(anchor) && anchor.anchor_role.is_optimized());
        let resident = self
            .llm_vlm_anchors
            .iter()
            .find(|anchor| matches(anchor) && anchor.anchor_role.is_resident());
        let interim_source = self
            .llm_vlm_anchors
            .iter()
            .find(|anchor| matches(anchor) && anchor.anchor_role == AnchorRole::Interim);
        LlmVlmModelQuantAnchors {
            resident,
            optimized,
            interim_source,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Audio anchor kind and linear-in-tokens scaling rule (`SW-7423` / `MMA-7`, `E1`, `E2`, `E7`).
// ---------------------------------------------------------------------------------------------

/// One measured audio memory anchor (YuE, YuE2, SheetSage2 transcription — `SW-7423` / `MMA-7`).
///
/// Carries its own anchor token count, measured peak bytes, and per-token linear scaling slope so
/// runtime minimum computation reads zero model files and never consults loader-closure currency
/// (`E7`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AudioMemoryAnchor {
    pub id: String,
    pub model_id: String,
    pub backend: AnchorBackend,
    pub tier: String,
    /// Audio job mode (e.g. `"generate"`, `"plan"`, `"transcribe"`).
    pub mode: String,
    /// Two-anchor role (`Resident`, `Optimized`, `ResidentAndOptimized`, or `Interim`).
    pub anchor_role: AnchorRole,
    /// Token count at which this anchor was captured (must be > 0).
    pub anchor_tokens: u64,
    /// Optional audio duration in seconds at the anchor capture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_duration_secs: Option<u32>,
    /// Measured peak bytes in the primary memory domain at `anchor_tokens` (must be > 0).
    pub peak_bytes: u64,
    /// Optional host-RAM peak bytes for discrete-GPU dual-domain audio jobs (e.g. YuE2 CUDA).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_peak_bytes: Option<u64>,
    /// Linear scaling slope in bytes per token (`E2`: Audio scales linearly in tokens).
    pub bytes_per_token: u64,
    /// Optional lower floor in bytes when scaling down below `anchor_tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_floor_bytes: Option<u64>,
    /// Optional context cap in tokens (e.g. 16,384 for YuE stage 1, 24,576 for YuE2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// Optional retained-evidence provenance (never consulted for runtime currency, `E7`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<AnchorSource>,
}

/// Lookup key for audio two-anchor resolution (`SW-7423` / `MMA-7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioAnchorKey<'a> {
    pub model_id: &'a str,
    pub backend: AnchorBackend,
    pub tier: &'a str,
    /// Optional audio mode filter; when `Some`, exact mode matches are preferred over mode-agnostic
    /// rows of the same `(model_id, backend, tier)` model quant.
    pub mode: Option<&'a str>,
}

impl<'a> AudioAnchorKey<'a> {
    pub const fn new(
        model_id: &'a str,
        backend: AnchorBackend,
        tier: &'a str,
        mode: Option<&'a str>,
    ) -> Self {
        Self {
            model_id,
            backend,
            tier,
            mode,
        }
    }
}

/// Resident, optimized, and optional D5 interim audio anchors for one model quant (`E1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioModelQuantAnchors<'a> {
    pub resident: Option<&'a AudioMemoryAnchor>,
    pub optimized: Option<&'a AudioMemoryAnchor>,
    pub interim_source: Option<&'a AudioMemoryAnchor>,
}

/// Request geometry for scaling a measured optimized audio anchor linearly in tokens (`E2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimizedAudioScaleRequest {
    /// Target token count (e.g. prompt + generated tokens or audio frame tokens; must be > 0).
    pub tokens: u64,
    /// Optional batch multiplier (e.g. `2` under CFG vs `1` without CFG; defaults to `1`).
    pub batch: u32,
}

impl OptimizedAudioScaleRequest {
    pub const fn new(tokens: u64) -> Self {
        Self { tokens, batch: 1 }
    }

    pub const fn with_batch(mut self, batch: u32) -> Self {
        self.batch = if batch == 0 { 1 } else { batch };
        self
    }

    /// Derive a token count from an audio duration in seconds and the model's frame/token rate.
    pub fn from_duration_secs(duration_secs: f64, tokens_per_sec: f64) -> Self {
        let tokens = if duration_secs.is_finite()
            && duration_secs > 0.0
            && tokens_per_sec.is_finite()
            && tokens_per_sec > 0.0
        {
            (duration_secs * tokens_per_sec).ceil().max(1.0) as u64
        } else {
            1
        };
        Self::new(tokens)
    }
}

impl AudioMemoryAnchor {
    /// Scale a measured optimized audio anchor to `request` linearly in tokens (`SW-7423`, `E2`).
    ///
    /// - Exact match (`effective_request_tokens == effective_anchor_tokens`, `batch == 1`) returns
    ///   `self.peak_bytes` byte-for-byte.
    /// - Larger token counts add `(req_tokens - anc_tokens) * bytes_per_token`, capped by
    ///   `max_tokens` when declared.
    /// - Smaller token counts subtract linearly down to `fixed_floor_bytes` (or the implied fixed
    ///   base `peak_bytes - anc_tokens * bytes_per_token`).
    /// - Never reads `self.source` or loader-closure currency (`E7`).
    pub fn scale_optimized_peak(&self, request: &OptimizedAudioScaleRequest) -> Option<u64> {
        if self.anchor_tokens == 0 || self.peak_bytes == 0 || request.tokens == 0 {
            return None;
        }
        let anc_tokens = self
            .max_tokens
            .map_or(self.anchor_tokens, |cap| self.anchor_tokens.min(cap.max(1)));
        let req_tokens_unbatched = self
            .max_tokens
            .map_or(request.tokens, |cap| request.tokens.min(cap.max(1)));
        let req_tokens = req_tokens_unbatched.saturating_mul(u64::from(request.batch.max(1)));
        let anc_token_bytes =
            u128::from(anc_tokens).saturating_mul(u128::from(self.bytes_per_token));
        let req_token_bytes =
            u128::from(req_tokens).saturating_mul(u128::from(self.bytes_per_token));
        let fixed_floor = u128::from(self.fixed_floor_bytes.unwrap_or_else(|| {
            u64::try_from(u128::from(self.peak_bytes).saturating_sub(anc_token_bytes)).unwrap_or(0)
        }));
        let scaled = if req_token_bytes >= anc_token_bytes {
            u128::from(self.peak_bytes).saturating_add(req_token_bytes - anc_token_bytes)
        } else {
            u128::from(self.peak_bytes)
                .saturating_sub(anc_token_bytes - req_token_bytes)
                .max(fixed_floor)
        };
        Some(u64::try_from(scaled).unwrap_or(u64::MAX))
    }
}

fn validate_audio_anchors(store: &MemoryAnchorStore) -> Result<(), String> {
    let mut seen = BTreeMap::new();
    for anchor in &store.audio_anchors {
        if anchor.id.trim().is_empty()
            || anchor.model_id.trim().is_empty()
            || anchor.tier.trim().is_empty()
            || anchor.mode.trim().is_empty()
        {
            return Err(format!(
                "audio memory anchor {:?} has an empty identity field",
                anchor.id
            ));
        }
        if anchor.anchor_tokens == 0 || anchor.peak_bytes == 0 {
            return Err(format!(
                "audio memory anchor {} has zero anchorTokens or peakBytes",
                anchor.id
            ));
        }
        if anchor.max_tokens == Some(0) {
            return Err(format!(
                "audio memory anchor {} has zero maxTokens",
                anchor.id
            ));
        }
        if let Some(floor) = anchor.fixed_floor_bytes {
            if floor > anchor.peak_bytes {
                return Err(format!(
                    "audio memory anchor {} has fixedFloorBytes ({floor}) exceeding peakBytes ({})",
                    anchor.id, anchor.peak_bytes
                ));
            }
        }
        let eff_anchor_tokens = anchor
            .max_tokens
            .map_or(anchor.anchor_tokens, |cap| anchor.anchor_tokens.min(cap));
        let token_bytes =
            u128::from(eff_anchor_tokens).saturating_mul(u128::from(anchor.bytes_per_token));
        if token_bytes > u128::from(anchor.peak_bytes) {
            return Err(format!(
                "audio memory anchor {} has effective token bytes ({token_bytes}) exceeding peakBytes ({})",
                anchor.id, anchor.peak_bytes
            ));
        }
        let key = (
            anchor.model_id.clone(),
            anchor.backend,
            anchor.tier.clone(),
            anchor.mode.clone(),
            anchor.anchor_role,
        );
        if let Some(prev) = seen.insert(key, anchor.id.as_str()) {
            return Err(format!(
                "duplicate audio memory anchor for ({}, {}, {}, {}, {}): {} and {}",
                anchor.model_id,
                anchor.backend.as_key(),
                anchor.tier,
                anchor.mode,
                anchor.anchor_role.as_key(),
                prev,
                anchor.id
            ));
        }
    }
    Ok(())
}

impl MemoryAnchorStore {
    /// Two-anchor lookup for an audio model quant (`SW-7423` / `MMA-7`, `E1`, `E7`).
    ///
    /// Prefers rows matching `key.mode` when provided, falling back to any mode of the same
    /// `(model_id, backend, tier)` model quant. Never consults loader-closure digests or currency.
    pub fn audio_anchors_for(&self, key: &AudioAnchorKey<'_>) -> AudioModelQuantAnchors<'_> {
        let matches_quant = |anchor: &AudioMemoryAnchor| {
            anchor.model_id == key.model_id
                && anchor.backend == key.backend
                && anchor.tier == key.tier
        };
        let find_role = |pred: fn(AnchorRole) -> bool| -> Option<&AudioMemoryAnchor> {
            if let Some(mode) = key.mode {
                if let Some(exact) = self.audio_anchors.iter().find(|anchor| {
                    matches_quant(anchor) && anchor.mode == mode && pred(anchor.anchor_role)
                }) {
                    return Some(exact);
                }
            }
            self.audio_anchors
                .iter()
                .find(|anchor| matches_quant(anchor) && pred(anchor.anchor_role))
        };
        AudioModelQuantAnchors {
            resident: find_role(AnchorRole::is_resident),
            optimized: find_role(AnchorRole::is_optimized),
            interim_source: find_role(|role| role == AnchorRole::Interim),
        }
    }
}

/// Verified catalog component byte totals for the six `minimax_h3_image` rows
/// (`config/manifests/builtin.models.jsonc`).
pub const fn minimax_h3_image_catalog_component_bytes(
    model_id: &str,
    backend: AnchorBackend,
    tier: &str,
) -> Option<ComponentBytes> {
    if !const_str_eq(model_id, "minimax_h3_image") {
        return None;
    }
    const DECODER: u64 = 2_336_975_375;
    match (backend, tier.as_bytes()) {
        (AnchorBackend::Mlx, b"bf16") => Some(ComponentBytes {
            conditioning: 61_850_519_945,
            transformer: 66_301_884_924,
            decoder: DECODER,
        }),
        (AnchorBackend::Mlx, b"q8") => Some(ComponentBytes {
            conditioning: 33_723_765_614,
            transformer: 35_310_991_850,
            decoder: DECODER,
        }),
        (AnchorBackend::Mlx, b"q4") => Some(ComponentBytes {
            conditioning: 18_722_713_964,
            transformer: 18_789_037_468,
            decoder: DECODER,
        }),
        (AnchorBackend::Candle, b"bf16") => Some(ComponentBytes {
            conditioning: 66_726_510_529,
            transformer: 66_301_884_924,
            decoder: DECODER,
        }),
        (AnchorBackend::Candle, b"q8") => Some(ComponentBytes {
            conditioning: 33_723_542_738,
            transformer: 35_310_991_850,
            decoder: DECODER,
        }),
        (AnchorBackend::Candle, b"q4") => Some(ComponentBytes {
            conditioning: 20_597_623_690,
            transformer: 18_789_037_468,
            decoder: DECODER,
        }),
        _ => None,
    }
}

/// Verified architecture facts for `minimax_h3_image` (`MiniMaxH3DitConfig::image()` +
/// `MiniMaxH3VaeConfig::image()` at pinned inference).
pub const fn minimax_h3_image_architecture_facts(model_id: &str) -> Option<ArchitectureFacts> {
    if !const_str_eq(model_id, "minimax_h3_image") {
        return None;
    }
    Some(ArchitectureFacts {
        attention_heads: Some(56),
        head_dim: Some(128),
        transformer_blocks: Some(50),
        patch_size: Some(2),
        latent_channels: Some(24),
        vae_spatial_scale: Some(16),
        vae_temporal_scale: Some(1),
        activation_dtype_width: Some(2),
    })
}

const fn const_str_eq(a: &str, b: &str) -> bool {
    let a = a.as_bytes();
    let b = b.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The canvas `provider` renders a `width x height` still on — what its activations are sized
/// from, and so what the image law scales between an anchor and a request (PR #3441 review).
///
/// The identity for every provider except MiniMax-H3-Image, which renders an output below the
/// default minimum generation area (about 4 MP) on an upscaled canvas and resizes it back. That
/// mapping is the engines' own: both `mlx-gen-minimax-h3` (`h3_image/memory.rs`,
/// `h3_image/admission.rs`) and `candle-gen-minimax-h3` (`image_memory_strategy.rs`
/// `admission_canvas`) size their resources from
/// [`gen_core::h3_image::generation_canvas`] at
/// [`gen_core::h3_image::MIN_GENERATION_AREA_DEFAULT`], and SceneWorks never overrides the area.
pub fn inference_canvas(provider: &str, width: u32, height: u32) -> (u32, u32) {
    match provider {
        "minimax_h3_image" => gen_core::h3_image::generation_canvas(
            width,
            height,
            gen_core::h3_image::MIN_GENERATION_AREA_DEFAULT,
        ),
        _ => (width, height),
    }
}

/// The transformer bytes a `bounded_transformer_residency` rung keeps RESIDENT: the law's window
/// share `transformer x min(window, blocks) / blocks`, rounded up (sc-22663, epic 22657 E3; the
/// worker's MLX estimate floor states the same share since sc-22667 whenever the facts carry a
/// block count, so both image lanes price one windowed residency). With no window the whole
/// transformer is resident; with a window but no block count — the default facts at this pin —
/// the share is UNKNOWABLE and the LAW keeps the whole transformer, the erring-large reading,
/// never zero. (The MLX floor's no-block-count arm is a separate, worker-side decision: it keeps
/// its pre-epic accounting so shipped admissions do not move before the pin bump.)
pub fn windowed_transformer_bytes(
    transformer: u64,
    window: Option<u32>,
    blocks: Option<u32>,
) -> u64 {
    match (window, blocks) {
        (Some(window), Some(blocks)) if blocks > 0 && window > 0 => u64::try_from(scale_up(
            i128::from(transformer),
            i128::from(window.min(blocks)),
            i128::from(blocks),
        ))
        .unwrap_or(transformer),
        _ => transformer,
    }
}

/// `bytes x num / den`, rounded UP so a scaled residue never loses a byte to integer division.
fn scale_up(bytes: i128, num: i128, den: i128) -> i128 {
    if den <= 0 || bytes <= 0 || num <= 0 {
        return 0;
    }
    div_ceil_i128(bytes * num, den)
}

/// A derived phase must be a positive byte count; zero or negative is refused, not clamped.
fn positive(bytes: i128) -> Option<u64> {
    (bytes > 0).then(|| u64::try_from(bytes).ok()).flatten()
}

// ---------------------------------------------------------------------------------------------
// MLX admission policy shared by the worker's fit gate and the memory adapter (sc-22738)
// ---------------------------------------------------------------------------------------------
//
// The memory adapter's ordinary LTX-2.3 capture admits through the SAME projection the worker's
// gate would build for the cell (epic 22723 sc-22738, review round 2). The three inputs that
// projection needs beyond the provider contract — the fixed unified-memory reserve, the generic
// activation allowance and the floor's weights arithmetic — were private to
// `crates/sceneworks-worker/src/{fit_gate,mlx_fit_gate}.rs`, and the adapter's first cut restated
// two of them as fresh literals and the third as a hand transcription. They are declared ONCE here;
// the worker reads its constants from these and both crates call [`floor_weights_bytes`]. A
// change to any of them therefore moves the worker's admission and the adapter's projection
// together, or not at all.

/// Bytes per binary gigabyte (GiB) — `hw.memsize / 1024³`, the unit every MLX budget figure is
/// stated in (`gpu::total_unified_memory_gb`, the epic's measured on-disk tables).
pub const BYTES_PER_GIB: f64 = 1_073_741_824.0;

/// The MLX lane's fixed unified-memory reserve: `mlx_fit_gate::live_request_budget` presents it as
/// `MemoryBudget::reserved_headroom_bytes` for every non-Mage engine, and
/// `MemoryBudget::effective_bytes` subtracts it before the shared predicate compares. Exact
/// verified cells do not use this number for their foreign demand (that is derived from captured
/// MLX/wired limits); it is Decision 2's promise that no-record/out-of-envelope/stale requests
/// take the legacy reserve rather than silently adopting a new policy.
pub const LEGACY_UNIFIED_FALLBACK_RESERVE_GB: f64 = 2.0;

/// The macOS OS/app reserve held out of unified memory for MLX residency policy and Iris MLX
/// training admission (`mlx_fit_gate::OS_APP_RESERVE_GB`, `iris_training::under_floor`). Declared
/// here so core minimum-memory admission (`MinimumReserveRule`) and worker admission share one
/// constant rather than two copies.
pub const MLX_OS_APP_RESERVE_GB: f64 = 4.0;

/// Dedicated-VRAM allocator/context slack the Candle lane charges once on top of a per-tier
/// measured peak (`fit_gate::dedicated_vram_reserve`, `vram_gate::HEADROOM_GB`). Declared here so
/// the catalog's memory guidance (`crate::memory_guidance`) quotes the same reserve the worker
/// admits with; the worker reads this constant rather than declaring a second copy.
pub const DEDICATED_VRAM_ALLOCATOR_SLACK_GB: f64 = 2.0;

/// The Candle lane's same-cell recapture allowance (`ladder_margin_policy::CANDLE_RECAPTURE_SPREAD`
/// documents its derivation and pins it against the evidence corpus). Declared here so the catalog's
/// SDXL endpoint guidance applies the allowance the worker admits with.
pub const CANDLE_ACTIVE_RECAPTURE_SPREAD: f64 = 0.02;

/// The MLX lane's generic flat activation allowance (`HEADROOM_GB`, sc-10863): the max
/// common-case measured 1024² transient (14.04 GiB) plus a ~4 GiB OS/app reserve. The video
/// lane's estimate floor is `floor weights + this` (`video_admission::floor_phase_peaks`), and a
/// provider decode profile only ever RAISES that floor (`profiled_floor_phase_peaks`).
pub const MLX_GENERIC_HEADROOM_GB: f64 = 18.0;

/// GiB to bytes, rounded to the nearest byte and clamped into `u64` — the worker's own conversion
/// (`mlx_fit_gate::gib_to_bytes`), so an allowance stated in GiB means the same byte count on both
/// sides of the seam.
pub fn gib_to_bytes(gib: f64) -> u64 {
    (gib * BYTES_PER_GIB).round().clamp(0.0, u64::MAX as f64) as u64
}

/// The contract facts the floor's weights term reads, lifted off `gen_core::MemoryProviderContract`
/// by each caller (this crate does not see gen-core's types). Every field is a declaration the
/// provider makes about itself; nothing here is a tuned coefficient.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FloorWeightsFacts {
    /// `asset_facts.conditioning_bytes` — the conditioning encoder stack.
    pub conditioning_bytes: u64,
    /// `asset_facts.base_bytes` — every resident weight of a plain render.
    pub base_bytes: u64,
    /// `asset_facts.transformer_bytes` — the load-exact transformer, evictable sub-stack included.
    pub transformer_bytes: u64,
    /// Bytes the provider declares it drops from INSIDE `transformer_bytes` before the declaring
    /// phase reaches steady state: `transformer_bytes - steady_state_transformer_bytes()`. Zero for
    /// every provider that has not adopted the sub-stack vocabulary.
    pub intra_transformer_evicted_bytes: u64,
    /// The sum of every auxiliary resident component (control branches, adapter stacks, …) the
    /// composition does NOT bound: `resident_components()` filtered to `kind.is_auxiliary()` and
    /// to `bounded_by` either absent or naming a rung the composition leaves disengaged.
    pub auxiliary_resident_bytes: u64,
}

/// Which reductions the engaged composition applies to [`FloorWeightsFacts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FloorWeightsComposition {
    /// `StagedResidency` engaged.
    pub staged: bool,
    /// `BoundedTransformerResidency` engaged.
    pub bounded_transformer: bool,
    /// What rung 4 keeps resident of the transformer once it has removed it: 0 on the video lane,
    /// the law's window share on the image lane. Ignored unless `bounded_transformer`.
    pub resident_window_bytes: u64,
}

/// The floor's per-rung WEIGHTS term (sc-18096), derived only from the provider's own
/// declarations:
///
/// * `staged` ⇒ the co-residency drop the rung exists for: the resident working set is the larger
///   of the conditioning stack and everything else (the `staged_weights_gb` split the load-time
///   gate has always used).
/// * `bounded_transformer` ⇒ the transformer's declared bytes leave the resident floor and the
///   rung's RESIDENT WINDOW comes back in, clamped at the load-exact transformer so no lane can
///   state more than it loads.
/// * The two reductions are EXCLUSIVE, not sequential. The staged reduction's clamp holds the lump
///   at `transformer_bytes` precisely so the precompute instant stays covered — and rung 4 then
///   removes that same `transformer_bytes`, sub-stack included. Applying both would leave
///   `max(0, decoder − evicted)` where the answer is `decoder`.
/// * A declared intra-transformer eviction leaves the floor only on the STAGED branch, and only
///   down to the load-exact transformer (sc-19721): the drop lowers the steady state, not the
///   peak, so it may only cancel against bytes provably NOT co-resident with the precompute instant.
/// * Rungs 2 and 3 bound TRANSIENTS, not weights, and take no reduction here.
/// * Unbounded auxiliary components stay resident.
pub fn floor_weights_bytes(facts: FloorWeightsFacts, composition: FloorWeightsComposition) -> u64 {
    let conditioning = facts.conditioning_bytes;
    // The load-exact non-conditioning working set: what the transformer's own phase holds while the
    // evictable sub-stack is still materialized.
    let heavy_load_exact = facts.base_bytes.saturating_sub(conditioning);
    let heavy = if composition.staged && !composition.bounded_transformer {
        heavy_load_exact
            .saturating_sub(facts.intra_transformer_evicted_bytes)
            .max(facts.transformer_bytes)
    } else if composition.bounded_transformer {
        heavy_load_exact
            .saturating_sub(facts.transformer_bytes)
            .saturating_add(
                composition
                    .resident_window_bytes
                    .min(facts.transformer_bytes),
            )
    } else {
        heavy_load_exact
    };
    let base = if composition.staged {
        conditioning.max(heavy)
    } else {
        conditioning.saturating_add(heavy)
    };
    base.saturating_add(facts.auxiliary_resident_bytes)
}

/// The workload axes of [`MemoryAnchor::derive_mlx_image_phase_peaks`]: geometry only. The lane
/// entry point prices the widest composition the lane can execute — the resident one, or the staged
/// one on an always-staging engine ([`MemoryAnchor::staged_residency_unconditional`]) — which
/// upper-bounds every composition the lane runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnchorMlxImageDeriveRequest {
    pub width: u32,
    pub height: u32,
}

/// Ceiling division on non-negative `i128` operands (`i128::div_ceil` is not stable).
fn div_ceil_i128(numerator: i128, denominator: i128) -> i128 {
    (numerator + denominator - 1) / denominator
}

/// One priced cell from [`MemoryAnchorStore::derive_video_phase_peaks_for_cell`]: the derived
/// phases, the anchor that priced them, and the component-delta bytes the sibling fall-through
/// added. Zero means one of two things and the caller can tell them apart from `anchor`: the
/// exact-cell path took no sibling at all, or every axis this derivation crossed is priced at a
/// legitimate zero (see [`LTX25_VARIANT_DELTA_COMPONENTS`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorCellDerivation<'a> {
    pub phases: AnchorDerivedPhases,
    pub anchor: &'a MemoryAnchor,
    pub delta_bytes: u64,
}

impl MemoryAnchorStore {
    /// The bound component delta for one `(model, lane, tier, axis, target value)`, or `None`
    /// when the shipped inventories price no such component — in which case the fall-through
    /// refuses that axis rather than inventing a size.
    pub fn component_delta_for(
        &self,
        model_id: &str,
        backend: AnchorBackend,
        tier: &str,
        axis: ComponentDeltaAxis,
        to: &str,
    ) -> Option<&ComponentDelta> {
        self.component_deltas.iter().find(|delta| {
            delta.model_id == model_id
                && delta.backend == backend
                && delta.tier == tier
                && delta.axis == axis
                && delta.to == to
        })
    }

    /// Price one `(model, lane, tier, transformer variant, decoder)` video cell: the exact anchor
    /// when the cell carries one, otherwise a SIBLING anchor of the same `(model, lane, tier)`
    /// plus the bound component deltas for every differing pipeline axis (epic 22505 E2,
    /// feature-end fix round — see the component-delta section comment for the conservative
    /// direction: deltas ADD the full shipped file size of components the target materializes and
    /// the sibling does not, and subtract nothing).
    ///
    /// The delta is added to every phase's RAW estimate before the shared
    /// [`ANCHOR_ALLOCATOR_ENVELOPE_MARGIN`] widening: on the MLX lane the allocator retains a
    /// component's bytes across phase transitions, so no phase can be exempted from the add, and
    /// widening after the add keeps the delta under the same allocator-envelope pricing as the
    /// anchored terms.
    ///
    /// Sibling choice is deterministic: the fewest differing axes win, then the lexicographically
    /// smallest anchor id. A sibling differing on an axis with NO bound delta row is skipped — the
    /// caller keeps its floor, never a guessed size. That is distinct from a row bound at ZERO
    /// bytes, which is a priced crossing that happens to cost nothing and is taken normally: the
    /// distilled variant materializes no component its dev sibling lacks, and refusing that
    /// crossing would discard a derivation the evidence fully supports.
    ///
    /// The pipeline axes are OPTIONAL (sc-22736): a request on a route without them resolves its
    /// axis-free anchor through [`Self::video_anchor_for`] and is priced by that anchor's
    /// measured-point bound; the sibling+delta fall-through below is LTX-2.5's — it crosses
    /// `(variant, decoder)` axes — so an axis-free request that has no exact anchor takes no
    /// sibling and keeps its floor.
    pub fn derive_video_phase_peaks_for_cell(
        &self,
        model_id: &str,
        backend: AnchorBackend,
        tier: &str,
        transformer_variant: Option<Ltx25TransformerVariant>,
        decoder: Option<Ltx25Decoder>,
        request: AnchorDeriveRequest,
    ) -> Option<AnchorCellDerivation<'_>> {
        if let Some(anchor) =
            self.video_anchor_for(model_id, backend, tier, transformer_variant, decoder)
        {
            return Some(AnchorCellDerivation {
                phases: anchor.derive_video_phase_peaks(request)?,
                anchor,
                delta_bytes: 0,
            });
        }
        let (Some(transformer_variant), Some(decoder)) = (transformer_variant, decoder) else {
            return None;
        };
        let mut candidates: Vec<(u32, &MemoryAnchor, u64)> = Vec::new();
        for anchor in self.anchors.iter().filter(|anchor| {
            anchor.model_id == model_id
                && anchor.backend == backend
                && anchor.tier == tier
                && anchor.transformer_variant.is_some()
                && anchor.decoder.is_some()
        }) {
            let mut differing = 0_u32;
            let mut delta_bytes = 0_u64;
            if anchor.transformer_variant != Some(transformer_variant) {
                differing += 1;
                let Some(delta) = self.component_delta_for(
                    model_id,
                    backend,
                    tier,
                    ComponentDeltaAxis::TransformerVariant,
                    transformer_variant_key(transformer_variant),
                ) else {
                    continue;
                };
                delta_bytes = delta_bytes.saturating_add(delta.bytes);
            }
            if anchor.decoder != Some(decoder) {
                differing += 1;
                let Some(delta) = self.component_delta_for(
                    model_id,
                    backend,
                    tier,
                    ComponentDeltaAxis::Decoder,
                    decoder_key(decoder),
                ) else {
                    continue;
                };
                delta_bytes = delta_bytes.saturating_add(delta.bytes);
            }
            candidates.push((differing, anchor, delta_bytes));
        }
        candidates.sort_by(|(left_axes, left, _), (right_axes, right, _)| {
            left_axes
                .cmp(right_axes)
                .then_with(|| left.id.cmp(&right.id))
        });
        for (_, sibling, delta_bytes) in candidates {
            let Some(raw) = sibling.derive_video_phase_estimates_raw(request) else {
                continue;
            };
            // The delta re-prices the SIBLING'S OWN measured intercepts (which embed its
            // component set); a phase priced by a cell-blind architecture bound takes no add —
            // the bound's provenance already upper-bounds every variant/decoder, and adding a
            // component the bound never held would only widen the estimate past what the
            // conservative rule requires.
            let priced = |estimate: RawPhaseEstimate| {
                if estimate.anchored {
                    estimate.bytes + i128::from(delta_bytes)
                } else {
                    estimate.bytes
                }
            };
            let Some(phases) = (|| {
                Some(AnchorDerivedPhases {
                    conditioning: video_admission_bytes(priced(raw.conditioning), backend)?,
                    denoise: video_admission_bytes(priced(raw.denoise), backend)?,
                    decode: video_admission_bytes(priced(raw.decode), backend)?,
                })
            })() else {
                continue;
            };
            return Some(AnchorCellDerivation {
                phases,
                anchor: sibling,
                delta_bytes,
            });
        }
        None
    }
}

#[cfg(test)]
#[path = "memory_anchor/tests.rs"]
mod tests;
