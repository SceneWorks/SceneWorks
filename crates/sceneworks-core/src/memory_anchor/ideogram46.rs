//! Phase accounting for the Ideogram 4.6 Dev still-image route.
//!
//! Geometry comes from the provider's ordered geometry plan and framed tokenizer. Component
//! bytes come from the exact tier's loader. These quantities are estimates and never populate
//! the measurement store.

use super::{
    widened, AnchorBackend, AnchorPhaseBytes, MemoryAnchor, MemoryAnchorStore, RequestRegime,
};
use crate::memory_calibration::AnchorRegime;

const PROVIDER: &str = "ideogram_4_6_dev";
const BF16: u128 = 2;
const F32: u128 = 4;
const RGB: u128 = 3;
const HIDDEN: u128 = 4608;
const TEXT_TAPS: u128 = 53_248;
const DIT_HEADS: u128 = 18;
const DIT_SCORES: u128 = 64 * 1024 * 1024;
const MLX_VAE_SCORES: u128 = 16 * 1024 * 1024;
const CANDLE_SCORES: u128 = 1_000_000_000;

type Size = (u32, u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReferenceGeometry {
    pub original: Size,
    pub snapped: Size,
}

/// Preserve the original and snapped sizes in the order used by provider conditioning.
/// `text_tokens` counts the framed prompt only. Generated tokens and reference tokens are
/// computed independently, so changing reference size never inflates the text encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry<'a> {
    pub canvas: Size,
    pub delivered: Size,
    pub references: &'a [ReferenceGeometry],
    pub text_tokens: u32,
    pub images: u32,
    /// True only when the provider will run Snapback on the delivered canvas.
    pub snapback: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkingSet {
    pub text: u64,
    pub transformer: u64,
    pub transformer_trunk: u64,
    /// Largest materialized layer, including any per-block weight auxiliaries for this tier.
    pub largest_block: u64,
    pub encoder: u64,
    pub decoder: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Estimate {
    /// Estimated backend working memory across the existing three recorded phases.
    pub device: AnchorPhaseBytes,
    /// Host image ownership, resize and Snapback. Candle charges this outside VRAM.
    pub host: u64,
}

impl Estimate {
    fn phases(self) -> [u64; 3] {
        [
            self.device.conditioning,
            self.device.denoise,
            self.device.decode,
        ]
    }
}

/// Exact geometry, settings and load peak retained beside each existing campaign capture.
/// These facts must be authenticated against the executed request before calling `derive`.
pub struct EndpointFacts<'a> {
    pub record_id: &'a str,
    pub geometry: Geometry<'a>,
    pub regime: RequestRegime,
    pub load_peak_bytes: u64,
}

/// These are estimates based on two measurements. The spread is disagreement between the
/// endpoint-adjusted predictions, not a statistical confidence interval. The worker still adds
/// its platform reserve.
pub struct DerivedEstimate<'a> {
    pub estimate: Estimate,
    pub endpoint_spread_bytes: u64,
    pub resident_record: &'a str,
    pub optimized_record: &'a str,
}

fn pixels((width, height): Size) -> u128 {
    u128::from(width) * u128::from(height)
}

fn query_tile_bytes(heads: u128, tokens: u128, limit: u128) -> u128 {
    let row = heads * tokens;
    let query_rows = tokens.min((limit / row).max(1));
    row * query_rows * BF16
}

fn vae_workspace(canvas: Size, tile: Option<u32>, scores: u128, backend: AnchorBackend) -> u128 {
    let area = pixels(canvas);
    let grid = area / 64;
    let conv_area = tile.map_or(area, |edge| area.min(u128::from(edge).pow(2)));
    // Full assembled BF16 feature plus the live group/conv workspace. Tiling still assembles full
    // activations; it only bounds the operator workspace and keeps global mid attention.
    let assembled = area * 128 * BF16;
    let conv = (match (backend, tile) {
        (AnchorBackend::Candle, None) => F32 * 2,
        _ => BF16,
    }) * 128
        * conv_area;
    let attention = query_tile_bytes(1, grid, scores) * 2 + 3 * grid * 512 * BF16;
    assembled + conv.max(attention)
}

pub fn price(
    geometry: Geometry<'_>,
    backend: AnchorBackend,
    resident: WorkingSet,
    regime: RequestRegime,
) -> Option<Estimate> {
    let Geometry {
        canvas,
        delivered,
        references,
        text_tokens,
        images,
        snapback,
    } = geometry;
    if canvas.0 == 0
        || canvas.1 == 0
        || canvas.0 % 16 != 0
        || canvas.1 % 16 != 0
        || pixels(delivered) == 0
        || text_tokens == 0
        || text_tokens > 2048
        || images == 0
        || references.iter().any(|r| {
            pixels(r.original) == 0
                || pixels(r.snapped) == 0
                || r.snapped.0 % 32 != 0
                || r.snapped.1 % 32 != 0
        })
        || regime.transformer_window == Some(0)
        || (!regime.staged && regime.transformer_window.is_some())
        || regime.attention_chunk_scores == Some(0)
        || regime
            .decode_tile
            .is_some_and(|tile| tile.edge == 0 || tile.overlap >= tile.edge)
        || resident.transformer_trunk > resident.transformer
    {
        return None;
    }
    let resident_all = u128::from(resident.text)
        + u128::from(resident.transformer)
        + u128::from(resident.encoder)
        + u128::from(resident.decoder);
    let transformer = u128::from(resident.transformer);
    let trunk = u128::from(resident.transformer_trunk);
    let live_window = regime.transformer_window.map_or(transformer, |blocks| {
        transformer.min(trunk + u128::from(resident.largest_block) * u128::from(blocks))
    });
    let (text_resident, reference_resident, denoise_resident, decode_resident) =
        match (backend, regime.staged) {
            (_, false) => (resident_all, resident_all, resident_all, resident_all),
            (AnchorBackend::Candle, true) => (
                u128::from(resident.text),
                u128::from(resident.encoder),
                live_window,
                u128::from(resident.decoder),
            ),
            (AnchorBackend::Mlx, true) => {
                let vae = u128::from(resident.encoder) + u128::from(resident.decoder);
                let tail_transformer = if regime.transformer_window.is_some() {
                    trunk
                } else {
                    transformer
                };
                (
                    u128::from(resident.text),
                    vae + tail_transformer,
                    vae + live_window,
                    vae + tail_transformer,
                )
            }
        };
    let text_rows = u128::from(text_tokens);
    let text_features = text_rows * TEXT_TAPS * BF16;
    let text_phase = text_resident + text_features * 2;

    let dit_scores = regime
        .attention_chunk_scores
        .map(u128::from)
        .unwrap_or(match backend {
            AnchorBackend::Mlx => DIT_SCORES,
            AnchorBackend::Candle => CANDLE_SCORES,
        });
    let vae_scores = match backend {
        AnchorBackend::Mlx => MLX_VAE_SCORES,
        AnchorBackend::Candle => dit_scores,
    };
    let mut ref_tokens = 0;
    let mut reference_phase = 0;
    let mut reference_host = 0;
    let mut reference_resize = 0;
    for reference in references {
        let area = pixels(reference.snapped);
        let tile = match backend {
            AnchorBackend::Mlx if area > 1024 * 1024 => Some(512),
            AnchorBackend::Candle if regime.staged && area > 2048 * 2048 => Some(512),
            _ => None,
        };
        let workspace = vae_workspace(reference.snapped, tile, vae_scores, backend);
        let prepared = area / 1024;
        // The previous packed results survive one current encoder invocation at a time.
        reference_phase = reference_phase.max(
            reference_resident
                + text_features
                + ref_tokens * 512 * F32
                + workspace
                + area * RGB * F32,
        );
        ref_tokens += prepared;
        reference_host += pixels(reference.original) * RGB;
        if reference.original != reference.snapped {
            let intermediate = u128::from(reference.snapped.0) * u128::from(reference.original.1);
            reference_resize = reference_resize.max((area + intermediate) * RGB);
        }
    }
    if ref_tokens > 20_480 {
        return None;
    }
    let packed_references = ref_tokens * 512 * F32;
    if references.len() > 1 {
        reference_phase =
            reference_phase.max(reference_resident + text_features + packed_references * 2);
    }

    let native_pixels = pixels(canvas);
    let image_tokens = native_pixels / 256;
    let tokens = image_tokens + text_rows + ref_tokens;
    let prepared = tokens * HIDDEN * BF16 * if ref_tokens > 0 { 4 } else { 3 };
    let qkv = tokens * HIDDEN * BF16 * 3;
    let mlp = tokens * 12_288 * BF16 * 2;
    let scores = query_tile_bytes(DIT_HEADS, tokens, dit_scores) * 2;
    let latent = image_tokens * 128 * F32;
    let queued_latents = if backend == AnchorBackend::Candle && regime.staged {
        latent * u128::from(images - 1)
    } else {
        0
    };
    let denoise = denoise_resident
        + text_features
        + packed_references
        + prepared
        + latent * 3
        + queued_latents
        + mlp.max(qkv + scores);

    let decode_tile = regime
        .decode_tile
        .map(|tile| tile.edge)
        .or_else(|| (backend == AnchorBackend::Mlx && native_pixels > 1024 * 1024).then_some(512));
    let retained = match backend {
        AnchorBackend::Mlx => text_features + packed_references + prepared,
        AnchorBackend::Candle if !regime.staged => text_features + packed_references,
        AnchorBackend::Candle => queued_latents,
    };
    let decode = decode_resident
        + retained
        + latent
        + vae_workspace(canvas, decode_tile, vae_scores, backend);

    let delivered_pixels = pixels(delivered);
    let prior_images = u128::from(images - 1) * delivered_pixels * RGB;
    let resize = if canvas == delivered {
        0
    } else {
        (native_pixels + u128::from(canvas.1) * u128::from(delivered.0)) * RGB
    };
    let snapback_workspace = if snapback {
        // Maximum of the Gaussian/core and chamfer/row-distance passes. The padded distance
        // plane is four bytes per pixel; the core and nearest-X planes are one byte each.
        4 * (u128::from(delivered.0) + 4) * (u128::from(delivered.1) + 4) + 2 * delivered_pixels
    } else {
        0
    };
    let host_decode =
        reference_host + prior_images + delivered_pixels * RGB + resize.max(snapback_workspace);
    let host = host_decode.max(reference_host + reference_resize);
    let host_decode_overlap = if backend == AnchorBackend::Mlx {
        host_decode
    } else {
        0
    };
    let host_resident = if backend == AnchorBackend::Mlx {
        reference_host
    } else {
        0
    };
    Some(Estimate {
        device: AnchorPhaseBytes {
            conditioning: u64::try_from(
                text_phase.max(
                    reference_phase
                        + if backend == AnchorBackend::Mlx {
                            reference_resize
                        } else {
                            0
                        },
                ) + host_resident,
            )
            .ok()?,
            denoise: u64::try_from(
                denoise
                    + host_resident
                    + if backend == AnchorBackend::Mlx {
                        prior_images
                    } else {
                        0
                    },
            )
            .ok()?,
            decode: u64::try_from(decode + host_decode_overlap).ok()?,
        },
        host: u64::try_from(host).ok()?,
    })
}

// Keep the existing store's identity and verified source receipts. A missing endpoint is not a
// usable calibration pair, and no other model, tier, or backend can substitute one.
fn endpoint<'a>(
    rows: &'a [MemoryAnchor],
    backend: AnchorBackend,
    tier: &str,
    regime: Option<AnchorRegime>,
    facts: &EndpointFacts<'_>,
) -> Option<&'a MemoryAnchor> {
    let mut matching = rows.iter().filter(|row| {
        row.model_id == PROVIDER
            && row.provider == PROVIDER
            && row.route == PROVIDER
            && row.backend == backend
            && row.tier == tier
            && row.regime == regime
            && row.source.record_id == facts.record_id
            && row.overlay.is_none()
            && row.geometry.frames == 1
            && (row.geometry.width, row.geometry.height) == facts.geometry.canvas
            && row.reference_count as usize == facts.geometry.references.len()
            && row.mode
                == if facts.geometry.references.is_empty() {
                    "text_to_image"
                } else {
                    "edit_image"
                }
            && facts.geometry.images == 1
            && facts.load_peak_bytes > 0
            && row.measured_regime.staged == facts.regime.staged
            && row.measured_regime.transformer_windowed == facts.regime.transformer_window.is_some()
            && row.measured_regime.decode_tiled == facts.regime.decode_tile.is_some()
            && row.measured_regime.attention_chunked
                == facts.regime.attention_chunk_scores.is_some()
    });
    let row = matching.next()?;
    matching.next().is_none().then_some(row)
}

/// Use the two endpoints as independent intercepts, with a component/shape correction from
/// each endpoint to the requested composition. The larger estimate and existing allocator
/// margin form the admission estimate. Load peaks are retained as a separate lower bound.
pub fn derive<'a>(
    store: &'a MemoryAnchorStore,
    backend: AnchorBackend,
    tier: &str,
    weights: WorkingSet,
    request: Geometry<'_>,
    regime: RequestRegime,
    resident: &EndpointFacts<'_>,
    optimized: &EndpointFacts<'_>,
) -> Option<DerivedEstimate<'a>> {
    if resident.geometry != optimized.geometry
        || resident.regime != RequestRegime::resident()
        || !optimized.regime.staged
        || optimized.regime.transformer_window.is_none()
        || optimized.regime.decode_tile.is_none()
        || optimized.regime.attention_chunk_scores.is_none()
    {
        return None;
    }
    let high = endpoint(&store.anchors, backend, tier, None, resident)?;
    let low = endpoint(
        &store.regime_anchors,
        backend,
        tier,
        Some(AnchorRegime::Optimized),
        optimized,
    )?;
    if high.source.record_id == low.source.record_id
        || high.source.loader_closure_digest != low.source.loader_closure_digest
    {
        return None;
    }

    let requested = price(request, backend, weights, regime)?;
    let predict = |row: &MemoryAnchor, facts: &EndpointFacts<'_>| {
        let basis = price(facts.geometry, backend, weights, facts.regime)?.phases();
        let observed = row.phase_active_peak_bytes;
        let peaks = [observed.conditioning, observed.denoise, observed.decode];
        if peaks.contains(&0) {
            return None;
        }
        // Explicitly preserve the measured intercept. The analytical model only supplies a
        // shape/component delta, so its fixed accounting bias cancels at the measured point.
        Some(std::array::from_fn::<_, 3, _>(|i| {
            i128::from(peaks[i]) + i128::from(requested.phases()[i]) - i128::from(basis[i])
        }))
    };
    let high_pred = predict(high, resident)?;
    let low_pred = predict(low, optimized)?;
    let phase = |i: usize| widened(high_pred[i].max(low_pred[i]));
    let spread = (0..3).map(|i| high_pred[i].abs_diff(low_pred[i])).max()?;
    let load = if regime == optimized.regime {
        optimized.load_peak_bytes
    } else {
        resident.load_peak_bytes.max(optimized.load_peak_bytes)
    };
    Some(DerivedEstimate {
        estimate: Estimate {
            device: AnchorPhaseBytes {
                conditioning: phase(0)?.max(load),
                denoise: phase(1)?,
                decode: phase(2)?,
            },
            host: requested.host,
        },
        endpoint_spread_bytes: u64::try_from(spread).ok()?,
        resident_record: &high.source.record_id,
        optimized_record: &low.source.record_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_anchor::DecodeTile;

    const WEIGHTS: WorkingSet = WorkingSet {
        text: 8 << 30,
        transformer: 18 << 30,
        transformer_trunk: 1 << 30,
        largest_block: 400 << 20,
        encoder: 80 << 20,
        decoder: 100 << 20,
    };

    fn geometry(references: &[ReferenceGeometry]) -> Geometry<'_> {
        Geometry {
            canvas: (4096, 4096),
            delivered: (4096, 4096),
            references,
            text_tokens: 64,
            images: 1,
            snapback: false,
        }
    }

    fn optimized() -> RequestRegime {
        RequestRegime {
            staged: true,
            decode_tile: Some(DecodeTile {
                edge: 512,
                overlap: 64,
            }),
            attention_chunk_scores: Some(64 << 20),
            transformer_window: Some(1),
        }
    }

    #[test]
    fn serial_ref_peak_tracks_largest_canvas_without_charging_reference_tokens_to_text() {
        let large = ReferenceGeometry {
            original: (2048, 2048),
            snapped: (2048, 2048),
        };
        let small = ReferenceGeometry {
            original: (1024, 2048),
            snapped: (1024, 2048),
        };
        let one = price(
            geometry(&[large]),
            AnchorBackend::Candle,
            WEIGHTS,
            RequestRegime::resident(),
        )
        .unwrap();
        let two = price(
            geometry(&[small, small]),
            AnchorBackend::Candle,
            WEIGHTS,
            RequestRegime::resident(),
        )
        .unwrap();
        assert!(one.device.conditioning > two.device.conditioning);
        assert_eq!(one.device.denoise, two.device.denoise);
        assert_eq!(one.device.decode, two.device.decode);

        let long = Geometry {
            text_tokens: 2048,
            ..geometry(&[])
        };
        let short = price(geometry(&[]), AnchorBackend::Candle, WEIGHTS, optimized()).unwrap();
        let long = price(long, AnchorBackend::Candle, WEIGHTS, optimized()).unwrap();
        assert_eq!(
            long.device.conditioning - short.device.conditioning,
            2 * 1984 * TEXT_TAPS as u64 * 2
        );
        assert!(long.device.denoise > short.device.denoise);
    }

    #[test]
    fn delivered_resize_and_snapback_charge_uma_and_host_but_keep_cuda_geometry() {
        let exact = geometry(&[]);
        let resized = Geometry {
            delivered: (5000, 3000),
            snapback: true,
            ..exact
        };
        let candle =
            |geometry| price(geometry, AnchorBackend::Candle, WEIGHTS, optimized()).unwrap();
        let mlx = |geometry| price(geometry, AnchorBackend::Mlx, WEIGHTS, optimized()).unwrap();
        assert_eq!(candle(exact).device, candle(resized).device);
        assert!(candle(resized).host > candle(exact).host);
        assert!(mlx(resized).device.decode > mlx(exact).device.decode);
        assert_eq!(mlx(resized).device.denoise, mlx(exact).device.denoise);
        assert!(mlx(exact).device.denoise > candle(exact).device.denoise);
    }

    #[test]
    fn candle_staged_batch_retains_latents_and_reference_order_is_live() {
        let exact = geometry(&[]);
        let count = Geometry { images: 3, ..exact };
        let candle =
            |geometry, regime| price(geometry, AnchorBackend::Candle, WEIGHTS, regime).unwrap();
        assert!(
            candle(count, optimized()).device.denoise > candle(exact, optimized()).device.denoise
        );
        assert_eq!(
            candle(count, RequestRegime::resident()).device,
            candle(exact, RequestRegime::resident()).device
        );
        let large = ReferenceGeometry {
            original: (2048, 2048),
            snapped: (2048, 2048),
        };
        let small = ReferenceGeometry {
            original: (1024, 2048),
            snapped: (1024, 2048),
        };
        let large_first = [large, small];
        let small_first = [small, large];
        let earlier = candle(geometry(&large_first), RequestRegime::resident());
        let later = candle(geometry(&small_first), RequestRegime::resident());
        assert!(later.device.conditioning > earlier.device.conditioning);
        assert_eq!(earlier.device.denoise, later.device.denoise);
    }
}
