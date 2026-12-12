//! Phase accounting for the Ideogram 4.6 Dev still-image route.
//!
//! Geometry comes from the provider's ordered geometry plan and framed tokenizer. Component
//! bytes come from the exact tier's loader. These quantities are estimates and never populate
//! the measurement store.

use super::{
    widened, AnchorBackend, AnchorPhaseBytes, MemoryAnchor, MemoryAnchorStore, RequestRegime,
};
use crate::memory_calibration::{AnchorRegime, DiagnosticMeasurement, Hardware};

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

/// Pixel geometry shared by worker admission and the native calibration adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestGeometry {
    pub canvas: Size,
    pub delivered: Size,
    pub references: Vec<ReferenceGeometry>,
    pub reference_tokens: u64,
    pub snapback: bool,
}

impl RequestGeometry {
    pub fn reference_resources(&self) -> Option<gen_core::MemoryReferenceResourceFacts> {
        (!self.references.is_empty()).then(|| gen_core::MemoryReferenceResourceFacts {
            conditioning_tokens: self.reference_tokens,
            prepared_canvases: self
                .references
                .iter()
                .map(|reference| reference.snapped)
                .collect(),
        })
    }

    pub fn from_request(
        requested: Size,
        originals: &[Size],
        snapback_enabled: bool,
    ) -> Result<Self, String> {
        let plan = crate::image_request::ideogram46_geometry(requested, originals)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            canvas: plan.generation_size,
            delivered: plan.output_size,
            references: originals
                .iter()
                .copied()
                .zip(plan.references)
                .map(|(original, snapped)| ReferenceGeometry { original, snapped })
                .collect(),
            reference_tokens: plan.reference_tokens as u64,
            snapback: snapback_enabled && originals.first() == Some(&plan.output_size),
        })
    }

    pub fn priced(&self, text_tokens: u32, images: u32) -> Geometry<'_> {
        Geometry {
            canvas: self.canvas,
            delivered: self.delivered,
            references: &self.references,
            text_tokens,
            images,
            snapback: self.snapback,
        }
    }

    /// Record the already-executed geometry in the existing calibration diagnostics.
    pub fn diagnostics(&self, images: u32) -> Vec<DiagnosticMeasurement> {
        let mut measurements = Vec::new();
        let mut push = |name: String, unit: &str, value| {
            measurements.push(DiagnosticMeasurement {
                name,
                unit: unit.into(),
                value,
            });
        };
        for (prefix, (width, height)) in [
            ("ideogram46Canvas", self.canvas),
            ("ideogram46Delivered", self.delivered),
        ] {
            push(format!("{prefix}Width"), "pixels", width.into());
            push(format!("{prefix}Height"), "pixels", height.into());
        }
        for (index, reference) in self.references.iter().enumerate() {
            for (kind, (width, height)) in [
                ("Original", reference.original),
                ("Snapped", reference.snapped),
            ] {
                push(
                    format!("ideogram46Reference{index}{kind}Width"),
                    "pixels",
                    width.into(),
                );
                push(
                    format!("ideogram46Reference{index}{kind}Height"),
                    "pixels",
                    height.into(),
                );
            }
        }
        push("ideogram46Images".into(), "count", images.into());
        push("ideogram46Snapback".into(), "count", self.snapback.into());
        measurements
    }
}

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
/// These facts must be authenticated against the executed request before estimating.
struct EndpointFacts<'a> {
    record_id: &'a str,
    geometry: Geometry<'a>,
    regime: RequestRegime,
    load_peak_bytes: u64,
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

/// Installed artifact identity supplied by the selected native load receipt.
pub struct ArtifactIdentity<'a> {
    pub repository: &'a str,
    pub revision: &'a str,
    pub native_inventory_sha256: &'a str,
}

/// Native load receipt ID uses this prefix followed by the consumed-file identity.
pub const PHYSICAL_DIGEST_PREFIX: &str = "ideogram.physical.sha256:";

/// Retain native receipt identity in the numeric diagnostics without replacing the campaign's
/// manifest-file inventory hash, which the harness independently verifies.
pub fn native_inventory_diagnostics(digest: &str) -> Option<Vec<DiagnosticMeasurement>> {
    if !super::is_sha256(digest) {
        return None;
    }
    (0..8)
        .map(|index| {
            Some(DiagnosticMeasurement {
                name: format!("ideogram46NativeDigest{index}"),
                unit: "count".into(),
                value: u32::from_str_radix(digest.get(index * 8..(index + 1) * 8)?, 16)
                    .ok()?
                    .into(),
            })
        })
        .collect()
}

struct RetainedEndpoint {
    fixture: String,
    inference_revision: String,
    hardware: Hardware,
    geometry: RequestGeometry,
    text_tokens: u32,
    images: u32,
    regime: RequestRegime,
    load_peak_bytes: u64,
}

// CUDA device indices identify slots. Keep the original hardware in each receipt, and
// require the same probe, card configuration and software stack when pairing slots.
fn compatible_endpoint_hardware(resident: &Hardware, optimized: &Hardware) -> bool {
    match (resident, optimized) {
        (Hardware::Cuda(resident), Hardware::Cuda(optimized)) => {
            let mut optimized = optimized.clone();
            optimized.device_id.clone_from(&resident.device_id);
            resident == &optimized
        }
        _ => resident == optimized,
    }
}

fn retained_endpoint(
    anchor: &MemoryAnchor,
    artifact: &ArtifactIdentity<'_>,
) -> Option<RetainedEndpoint> {
    use serde_json::Value;
    let (_, raw) = super::PACKAGED_MEMORY_ANCHOR_SOURCES
        .iter()
        .find(|(path, _)| *path == anchor.source.path)?;
    let bundle: Value = serde_json::from_str(raw).ok()?;
    let record = bundle.get("records")?.as_array()?.iter().find(|record| {
        record.get("id").and_then(Value::as_str) == Some(anchor.source.record_id.as_str())
    })?;
    let hardware: Hardware = serde_json::from_value(record.get("hardware")?.clone()).ok()?;
    if !matches!(
        (anchor.backend, &hardware),
        (AnchorBackend::Candle, Hardware::Cuda(_)) | (AnchorBackend::Mlx, Hardware::Mlx(_))
    ) {
        return None;
    }
    let string = |path| record.pointer(path).and_then(Value::as_str);
    if string("/evidenceScope") != Some("authoritative")
        || !matches!(string("/status"), Some("runtime_complete" | "complete"))
        || record.pointer("/repositories/inference/dirty")?.as_bool()?
        || record
            .pointer("/repositories/sceneWorks/dirty")?
            .as_bool()?
        || string("/artifact/repository") != Some(artifact.repository)
        || string("/artifact/resolvedRevision") != Some(artifact.revision)
        || string("/artifact/variant") != Some(anchor.tier.as_str())
    {
        return None;
    }
    let diagnostics = record.pointer("/diagnostics/measurements")?.as_array()?;
    let measure = |name: &str, unit: &str| {
        let mut entries = diagnostics
            .iter()
            .filter(|entry| entry.get("name").and_then(Value::as_str) == Some(name));
        let entry = entries.next()?;
        if entries.next().is_some() || entry.get("unit")?.as_str()? != unit {
            return None;
        }
        entry.get("value")?.as_u64()
    };
    let size = |prefix: &str| {
        Some((
            u32::try_from(measure(&format!("{prefix}Width"), "pixels")?).ok()?,
            u32::try_from(measure(&format!("{prefix}Height"), "pixels")?).ok()?,
        ))
    };
    // Bind against the inventory sealed by the native loader, also available on captures
    // without a physical source session.
    if native_inventory_diagnostics(artifact.native_inventory_sha256)?
        .iter()
        .any(|entry| measure(&entry.name, &entry.unit) != Some(entry.value))
    {
        return None;
    }
    let originals = (0..anchor.reference_count)
        .map(|index| size(&format!("ideogram46Reference{index}Original")))
        .collect::<Option<Vec<_>>>()?;
    let snapback = match measure("ideogram46Snapback", "count")? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let geometry = RequestGeometry::from_request(
        (anchor.geometry.width, anchor.geometry.height),
        &originals,
        snapback,
    )
    .ok()?;
    if geometry.canvas != size("ideogram46Canvas")?
        || geometry.delivered != size("ideogram46Delivered")?
        || geometry.snapback != snapback
        || geometry
            .references
            .iter()
            .enumerate()
            .any(|(index, reference)| {
                Some(reference.snapped) != size(&format!("ideogram46Reference{index}Snapped"))
            })
    {
        return None;
    }

    let params = record.pointer("/strategy/parameters")?.as_object()?;
    let number = |name| params.get(name).and_then(Value::as_u64);
    let measured = &anchor.measured_regime;
    let decode_tile = if measured.decode_tiled {
        Some(super::DecodeTile {
            edge: u32::try_from(number("decodeTileEdge")?).ok()?,
            overlap: u32::try_from(number("decodeOverlap")?).ok()?,
        })
    } else {
        None
    };
    let transformer_window = if measured.transformer_windowed {
        if params.get("transformerWindowComponent")?.as_str()? != "dit" {
            return None;
        }
        Some(u32::try_from(number("transformerWindowSize")?).ok()?)
    } else {
        None
    };
    let attention_chunk_scores = if measured.attention_chunked {
        Some(number("attentionChunkSize")?)
    } else {
        None
    };
    Some(RetainedEndpoint {
        fixture: string("/fixture")?.to_owned(),
        inference_revision: string("/repositories/inference/revision")
            .filter(|revision| super::is_revision(revision))?
            .to_owned(),
        hardware,
        geometry,
        text_tokens: u32::try_from(measure("ideogram46FramedTextTokens", "count")?).ok()?,
        images: u32::try_from(measure("ideogram46Images", "count")?).ok()?,
        regime: RequestRegime {
            staged: measured.staged,
            decode_tile,
            transformer_window,
            attention_chunk_scores,
        },
        load_peak_bytes: measure("ideogram46LoadPeak", "bytes")?,
    })
}

/// Verified endpoint pair captured together for one backend and installed tier.
pub struct PackagedEndpoints<'a> {
    store: &'a MemoryAnchorStore,
    resident: (&'a MemoryAnchor, RetainedEndpoint),
    optimized: (&'a MemoryAnchor, RetainedEndpoint),
    backend: AnchorBackend,
}

impl PackagedEndpoints<'static> {
    /// Resolve the two native capture records once, before pricing multiple rungs.
    pub fn resolve(
        backend: AnchorBackend,
        tier: &str,
        artifact: &ArtifactIdentity<'_>,
    ) -> Option<Self> {
        let store = super::packaged_memory_anchors()?;
        let matching = |row: &&MemoryAnchor| {
            row.model_id == PROVIDER
                && row.provider == PROVIDER
                && row.route == PROVIDER
                && row.tier == tier
                && row.backend == backend
                && row.overlay.is_none()
        };
        let mut resident = store
            .anchors
            .iter()
            .filter(matching)
            .filter(|row| row.regime.is_none());
        let mut optimized = store
            .regime_anchors
            .iter()
            .filter(matching)
            .filter(|row| row.regime == Some(AnchorRegime::Optimized));
        let high = resident.next()?;
        let low = optimized.next()?;
        if resident.next().is_some() || optimized.next().is_some() {
            return None;
        }
        let retained = retained_endpoint(high, artifact)?;
        let bounded = retained_endpoint(low, artifact)?;
        if retained.fixture != bounded.fixture
            || !compatible_endpoint_hardware(&retained.hardware, &bounded.hardware)
            || retained.inference_revision != bounded.inference_revision
        {
            return None;
        }
        Some(Self {
            store,
            resident: (high, retained),
            optimized: (low, bounded),
            backend,
        })
    }
}

impl<'a> PackagedEndpoints<'a> {
    pub fn estimate(
        &self,
        weights: WorkingSet,
        request: Geometry<'_>,
        regime: RequestRegime,
    ) -> Option<DerivedEstimate<'a>> {
        derive(self, weights, request, regime)
    }
}

impl RetainedEndpoint {
    fn facts<'a>(&'a self, row: &'a MemoryAnchor) -> EndpointFacts<'a> {
        EndpointFacts {
            record_id: &row.source.record_id,
            geometry: self.geometry.priced(self.text_tokens, self.images),
            regime: self.regime,
            load_peak_bytes: self.load_peak_bytes,
        }
    }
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
    let conv = match backend {
        AnchorBackend::Mlx => BF16 * 128 * conv_area,
        AnchorBackend::Candle => {
            let group_workspace = F32 * 2 * 128 * conv_area;
            let convolution_columns = (conv_area * 128 * 9).min(1 << 30) * BF16;
            group_workspace + convolution_columns
        }
    };
    let attention = query_tile_bytes(1, grid, scores) * 2 + 3 * grid * 512 * BF16;
    assembled + conv.max(attention)
}

/// Candle processes images and guidance branches serially. An additive projection can hold
/// three FP32 output buffers, or an FP32 input, rank projection and output.
pub fn candle_lora_workspace_bytes(geometry: Geometry<'_>, factor_bytes: u64) -> u64 {
    let text = u128::from(geometry.text_tokens);
    let references: u128 = geometry
        .references
        .iter()
        .map(|reference| pixels(reference.snapped) / 1024)
        .sum();
    let rows = pixels(geometry.canvas) / 256 + text + references;
    // The narrowest input/output sum is the 128-channel patch embedding. The native
    // receipt prices source factors at F32, bounding the rank of any one projection.
    let rank = u128::from(factor_bytes) / (F32 * (128 + HIDDEN));
    let projection = |rows: u128, input: u128, output: u128| {
        F32 * rows
            * (input + rank + output)
                .max(input + 2 * output)
                .max(3 * output)
    };
    [
        projection(rows, HIDDEN, 3 * HIDDEN),
        projection(rows, HIDDEN, 12_288),
        projection(rows, 12_288, HIDDEN),
        projection(text, 13 * 4096, HIDDEN),
        projection(references, 512, HIDDEN),
        projection(1, 512, 4 * HIDDEN),
    ]
    .into_iter()
    .max()
    .unwrap_or_default()
    .min(u128::from(u64::MAX)) as u64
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
fn derive<'a>(
    endpoints: &PackagedEndpoints<'a>,
    weights: WorkingSet,
    request: Geometry<'_>,
    regime: RequestRegime,
) -> Option<DerivedEstimate<'a>> {
    let store = endpoints.store;
    let backend = endpoints.backend;
    let tier = &endpoints.resident.0.tier;
    let resident = &endpoints.resident.1.facts(endpoints.resident.0);
    let optimized = &endpoints.optimized.1.facts(endpoints.optimized.0);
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
    if high.source.record_id == low.source.record_id {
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

    #[test]
    fn cuda_endpoints_can_pair_matching_cards_in_different_slots() {
        use crate::memory_calibration::CudaHardware;

        let resident = CudaHardware {
            probe: "nvidia-smi".into(),
            memory_bytes: 96 << 30,
            device_id: "1".into(),
            name: "RTX PRO 6000 Blackwell Max-Q".into(),
            compute_capability: "12.0".into(),
            driver_version: "621.47".into(),
            runtime_version: "12.9".into(),
        };
        let mut optimized = resident.clone();
        optimized.device_id = "0".into();
        let resident = Hardware::Cuda(resident);
        assert!(compatible_endpoint_hardware(
            &resident,
            &Hardware::Cuda(optimized.clone())
        ));

        optimized.runtime_version = "13.0".into();
        assert!(!compatible_endpoint_hardware(
            &resident,
            &Hardware::Cuda(optimized)
        ));
    }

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
