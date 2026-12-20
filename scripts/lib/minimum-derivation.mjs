/**
 * SW-7418 (MMA-2) — Pure-JS mirror of `crates/sceneworks-core/src/memory_anchor.rs`'s two-anchor
 * minimum-memory derivation (`ModelQuantAnchors::minimum_at_anchor_geometry`,
 * `derive_d5_interim_image_minimum`, `derive_d5_interim_video_minimum`).
 *
 * Uses exact `BigInt` integer arithmetic matching Rust's `i128` / `u128` ceiling-division rules so
 * the minimum bytes published in `docs/generated/memory-matrix.{json,md}` match the runtime's
 * `MemoryAnchorStore::cell_minimum` byte-for-byte.
 */

import { canonicalModelQuantId } from "./model-quant-facts.mjs";

const DEFAULT_CONDITIONING_TOKENS = 512n;
const LTX_LATENT_PATCH_EDGE_PX = 32n;
const LTX_TEMPORAL_SCALE = 8n;
const COND_PER_TOKEN_BYTES = 131_072n;
const COND_DEFERRED_BOUND_BYTES = 12_900_000_000n;
const DENOISE_PER_TOKEN_BYTES = 335_872n;
const DENOISE_WINDOWED_BASE_BYTES = 2_650_000_000n;
const DECODE_PER_VOXEL_BYTES = 63n;
const DECODE_TILE_WORKSPACE_BYTES = 7_000_000_000n;
const DECODE_TILED_PER_VOXEL_BYTES = 12n;
const MLX_ACTIVE_RECAPTURE_SPREAD = 0.1260183508475594;
const ANCHOR_ALLOCATOR_ENVELOPE_MARGIN = 0.17;
const MINIMAX_H3_MIN_GENERATION_AREA = 4_194_304;

const compareText = (left, right) => (left < right ? -1 : left > right ? 1 : 0);

function divCeil(num, den) {
  return (num + den - 1n) / den;
}

function scaleUp(bytes, num, den) {
  if (den <= 0n || bytes <= 0n || num <= 0n) return 0n;
  return divCeil(bytes * num, den);
}

function bigMin(a, b) {
  return a < b ? a : b;
}

function bigMax(a, b) {
  return a > b ? a : b;
}

function inferenceCanvas(provider, width, height) {
  if (provider === "minimax_h3_image") {
    const scale = Math.max(1.0, Math.sqrt(MINIMAX_H3_MIN_GENERATION_AREA / (width * height)));
    const round32 = (value) => Math.max(32, Math.round(value / 32) * 32);
    return [round32(width * scale), round32(height * scale)];
  }
  return [width, height];
}

export function measuredPeakBytes(anchor) {
  const p = anchor?.phaseActivePeakBytes;
  if (!p) return null;
  return Math.max(p.conditioning, p.denoise, p.decode);
}

function windowedTransformerBytes(transformer, window, blocks) {
  if (window != null && blocks != null && blocks > 0 && window > 0) {
    const w = BigInt(Math.min(window, blocks));
    const b = BigInt(blocks);
    return scaleUp(BigInt(transformer), w, b);
  }
  return BigInt(transformer);
}

function tileChunkPixels(tile, requestWidth) {
  if (!tile || tile.edge <= 0 || tile.overlap >= tile.edge) return null;
  const edge = BigInt(tile.edge);
  const stride = BigInt(tile.edge - tile.overlap);
  const tileArea = edge * edge;
  const hostBand = stride * BigInt(requestWidth);
  return bigMax(tileArea, hostBand);
}

function optimizedRequestRegime(anchor) {
  const m = anchor.implementedMeasures ?? {
    staged: !anchor.stagedResidencyStructurallyNotApplicable,
    decodeTiled: true,
    attentionChunked: true,
    transformerWindowed: true,
  };
  return {
    staged: Boolean(m.staged || anchor.stagedResidencyUnconditional || anchor.stagedResidencyRequired),
    decodeTile: m.decodeTiled ? { edge: 256, overlap: 64 } : null,
    attentionChunkScores: m.attentionChunked ? 64n * 1024n * 1024n : null,
    transformerWindow: m.transformerWindowed ? 1 : null,
  };
}

function deriveImagePhaseSplitStrict(anchor, width, height, regime, components, facts) {
  if (width <= 0 || height <= 0) return null;
  if (anchor.transformerVariant != null || anchor.decoder != null || anchor.geometry?.frames !== 1) {
    return null;
  }
  const [anchorW, anchorH] = inferenceCanvas(anchor.provider, anchor.geometry.width, anchor.geometry.height);
  const [reqW, reqH] = inferenceCanvas(anchor.provider, width, height);
  const measured = anchor.measuredRegime;
  if (
    (measured.decodeTiled && !regime.decodeTile) ||
    (measured.attentionChunked && regime.attentionChunkScores == null) ||
    (measured.transformerWindowed && regime.transformerWindow == null)
  ) {
    return null;
  }
  const conditioning = BigInt(components.conditioning);
  const transformer = BigInt(components.transformer);
  const decoder = BigInt(components.decoder);
  const everything = conditioning + transformer + decoder;

  const [anchorCond, anchorDen, anchorDec] = measured.staged
    ? [conditioning, transformer, decoder]
    : [everything, everything, everything];

  const peaks = anchor.phaseActivePeakBytes;
  const condResidue = BigInt(peaks.conditioning) - anchorCond;
  const denResidue = BigInt(peaks.denoise) - anchorDen;
  const decResidue = BigInt(peaks.decode) - anchorDec;
  if (condResidue < 0n || denResidue < 0n || decResidue < 0n) return null;

  return scaleImageResidues({
    anchorW,
    anchorH,
    reqW,
    reqH,
    measured,
    regime,
    components,
    facts,
    condResidue,
    denResidue,
    decResidue,
  });
}

function deriveImagePhaseSplitProgressive(anchor, width, height, regime, components, facts) {
  const [anchorW, anchorH] = inferenceCanvas(anchor.provider, anchor.geometry.width, anchor.geometry.height);
  const [reqW, reqH] = inferenceCanvas(anchor.provider, width, height);
  const measured = anchor.measuredRegime;
  const conditioning = BigInt(components.conditioning);
  const transformer = BigInt(components.transformer);
  const decoder = BigInt(components.decoder);
  const everything = conditioning + transformer + decoder;

  const peaks = anchor.phaseActivePeakBytes;
  let condBase;
  let denBase;
  let decBase;
  if (measured.staged) {
    condBase = conditioning;
    denBase = transformer;
    decBase = decoder;
  } else {
    condBase = BigInt(peaks.conditioning) >= everything ? everything : conditioning;
    denBase =
      BigInt(peaks.denoise) >= everything
        ? everything
        : BigInt(peaks.denoise) >= conditioning + transformer
          ? conditioning + transformer
          : transformer;
    decBase = BigInt(peaks.decode) >= everything ? everything : decoder;
  }
  const condResidue = bigMax(0n, BigInt(peaks.conditioning) - condBase);
  const denResidue = bigMax(0n, BigInt(peaks.denoise) - denBase);
  const decResidue = bigMax(0n, BigInt(peaks.decode) - decBase);

  return scaleImageResidues({
    anchorW,
    anchorH,
    reqW,
    reqH,
    measured,
    regime,
    components,
    facts,
    condResidue,
    denResidue,
    decResidue,
    phaseBases: { condBase, denBase, decBase },
  });
}

function scaleImageResidues({
  anchorW,
  anchorH,
  reqW,
  reqH,
  measured,
  regime,
  components,
  facts,
  condResidue,
  denResidue,
  decResidue,
  phaseBases = null,
}) {
  const conditioning = BigInt(components.conditioning);
  const transformer = BigInt(components.transformer);
  const decoder = BigInt(components.decoder);
  const everything = conditioning + transformer + decoder;
  const batch = 1n;
  const anchorPixels = BigInt(anchorW) * BigInt(anchorH);
  const requestPixels = BigInt(reqW) * BigInt(reqH);
  const defaultTokens = DEFAULT_CONDITIONING_TOKENS;
  const conditioningTokens = DEFAULT_CONDITIONING_TOKENS;

  const tokenStride =
    facts.vaeSpatialScale > 0 && facts.patchSize > 0
      ? BigInt(facts.vaeSpatialScale) * BigInt(facts.patchSize)
      : null;
  const tokens = (w, h, condTok) =>
    tokenStride == null ? null : divCeil(BigInt(w), tokenStride) * divCeil(BigInt(h), tokenStride) + condTok;
  const anchorTokens = tokens(anchorW, anchorH, defaultTokens);
  const requestTokens = tokens(reqW, reqH, conditioningTokens);
  const [linearNum, linearDen] =
    requestTokens != null && anchorTokens != null && anchorTokens > 0n
      ? [requestTokens * batch, anchorTokens]
      : [requestPixels * batch, anchorPixels];

  const windowedTransformer = windowedTransformerBytes(
    components.transformer,
    regime.transformerWindow,
    facts.transformerBlocks ?? null,
  );
  const ditDrop = transformer - windowedTransformer;
  let reqCond;
  let reqDen;
  let reqDec;
  if (regime.staged) {
    reqCond = conditioning;
    reqDen = windowedTransformer;
    reqDec = decoder;
  } else if (phaseBases != null) {
    // Progressive fallback: never re-add components that were not subtracted from `peaks`.
    reqCond =
      phaseBases.condBase === everything ? bigMax(0n, phaseBases.condBase - ditDrop) : phaseBases.condBase;
    reqDen = bigMax(0n, phaseBases.denBase - ditDrop);
    reqDec =
      phaseBases.decBase === everything ? bigMax(0n, phaseBases.decBase - ditDrop) : phaseBases.decBase;
  } else {
    const all = conditioning + windowedTransformer + decoder;
    reqCond = all;
    reqDen = all;
    reqDec = all;
  }

  const condAct = scaleUp(condResidue * batch, conditioningTokens, defaultTokens);

  const scoreBytes = (w, h, condTok, b) => {
    if (!(facts.attentionHeads > 0) || !(facts.activationDtypeWidth > 0)) return null;
    const tok = tokens(w, h, condTok);
    if (tok == null) return null;
    return BigInt(facts.attentionHeads) * tok * tok * BigInt(facts.activationDtypeWidth) * b;
  };
  const anchorScores = scoreBytes(anchorW, anchorH, defaultTokens, 1n);
  let denAct;
  if (anchorScores != null && measured.attentionChunked) {
    denAct = scaleUp(denResidue, linearNum, linearDen);
  } else if (anchorScores != null) {
    const observedScores = bigMin(anchorScores, denResidue);
    const nonScore = denResidue - observedScores;
    const unchunkedScores = scoreBytes(reqW, reqH, conditioningTokens, batch);
    if (unchunkedScores == null) return null;
    const scaledScores = scaleUp(observedScores, unchunkedScores, anchorScores);
    const elem = BigInt(facts.activationDtypeWidth || 1);
    const scoreTerm =
      regime.attentionChunkScores != null
        ? bigMin(regime.attentionChunkScores * elem, scaledScores)
        : scaledScores;
    denAct = scaleUp(nonScore, linearNum, linearDen) + scoreTerm;
  } else {
    const linear = scaleUp(denResidue, requestPixels * batch, anchorPixels);
    const quadratic = scaleUp(
      denResidue,
      requestPixels * requestPixels * batch,
      anchorPixels * anchorPixels,
    );
    denAct = bigMax(linear, quadratic);
  }

  let decScaled = scaleUp(decResidue, requestPixels * batch, anchorPixels);
  if (regime.decodeTile && !measured.decodeTiled && facts.activationDtypeWidth > 0) {
    const floor = bigMin(
      requestPixels * (3n * batch * BigInt(facts.activationDtypeWidth) + 4n),
      decScaled,
    );
    const chunk = tileChunkPixels(regime.decodeTile, reqW);
    if (chunk == null) return null;
    decScaled = floor + scaleUp(decScaled - floor, bigMin(chunk, requestPixels), requestPixels);
  }

  const outCond = reqCond + condAct;
  const outDen = reqDen + denAct;
  const outDec = reqDec + decScaled;
  if (outCond <= 0n || outDen <= 0n || outDec <= 0n) return null;
  return {
    conditioning: Number(outCond),
    denoise: Number(outDen),
    decode: Number(outDec),
  };
}

export function deriveD5InterimImageMinimum(anchor, width, height) {
  if (
    anchor.underivedReason ||
    anchor.geometry?.frames !== 1 ||
    anchor.transformerVariant != null ||
    anchor.decoder != null ||
    !anchor.componentBytes
  ) {
    return null;
  }
  const regime = optimizedRequestRegime(anchor);
  const facts = anchor.architectureFacts ?? {};
  const strict = deriveImagePhaseSplitStrict(anchor, width, height, regime, anchor.componentBytes, facts);
  if (strict !== null) return strict;
  return deriveImagePhaseSplitProgressive(anchor, width, height, regime, anchor.componentBytes, facts);
}

function widenedBy(bytes, margin) {
  if (bytes <= 0n) return null;
  const widened = Math.ceil(Number(bytes) * (1.0 + margin));
  return Number.isFinite(widened) ? widened : null;
}

function videoAdmissionBytes(bytes, backend) {
  const margin = backend === "mlx" ? MLX_ACTIVE_RECAPTURE_SPREAD : ANCHOR_ALLOCATOR_ENVELOPE_MARGIN;
  return widenedBy(bytes, margin);
}

function latentTokens(width, height, frames) {
  const patchesW = divCeil(BigInt(width), LTX_LATENT_PATCH_EDGE_PX);
  const patchesH = divCeil(BigInt(height), LTX_LATENT_PATCH_EDGE_PX);
  const latentFrames = 1n + divCeil(BigInt(Math.max(0, frames - 1)), LTX_TEMPORAL_SCALE);
  return patchesW * patchesH * latentFrames;
}

function voxels(width, height, frames) {
  return BigInt(width) * BigInt(height) * BigInt(frames);
}

export function deriveD5InterimVideoMinimum(anchor, width, height, frames) {
  if (anchor.underivedReason || !(anchor.geometry?.frames > 1)) return null;
  if (width <= 0 || height <= 0 || frames <= 0) return null;
  const request = {
    width,
    height,
    frames,
    decodeTiled: true,
    transformerWindowed: true,
    deferredMaterialization: true,
  };
  const measuredRegimePrices = () => {
    if (anchor.measuredRegime.decodeTiled && !request.decodeTiled) return false;
    if (anchor.measuredRegime.transformerWindowed && !request.transformerWindowed) return false;
    if (anchor.loadShape === "deferred_materialization" && !request.deferredMaterialization) return false;
    return true;
  };
  let rawCond;
  let rawDen;
  let rawDec;
  if (anchor.transformerVariant == null || anchor.decoder == null) {
    const reqPx = BigInt(width) * BigInt(height);
    const ancPx = BigInt(anchor.geometry.width) * BigInt(anchor.geometry.height);
    if (reqPx > ancPx || frames > anchor.geometry.frames || !measuredRegimePrices()) return null;
    rawCond = BigInt(anchor.phaseActivePeakBytes.conditioning);
    rawDen = BigInt(anchor.phaseActivePeakBytes.denoise);
    rawDec = BigInt(anchor.phaseActivePeakBytes.decode);
  } else {
    if (!measuredRegimePrices()) return null;
    const tok = latentTokens(width, height, frames);
    const vox = voxels(width, height, frames);
    rawCond = COND_DEFERRED_BOUND_BYTES;
    rawDen = DENOISE_WINDOWED_BASE_BYTES + DENOISE_PER_TOKEN_BYTES * tok;
    rawDec = DECODE_TILE_WORKSPACE_BYTES + DECODE_TILED_PER_VOXEL_BYTES * vox;
  }
  const conditioning = videoAdmissionBytes(rawCond, anchor.backend);
  const denoise = videoAdmissionBytes(rawDen, anchor.backend);
  const decode = videoAdmissionBytes(rawDec, anchor.backend);
  if (conditioning == null || denoise == null || decode == null) return null;
  return { conditioning, denoise, decode };
}

/**
 * Group every image/video anchor in `store.anchors` and `store.regimeAnchors` by canonical
 * `modelQuantId`, resolving each model quant's `(resident, optimized, interimSource)` slots
 * identically to `MemoryAnchorStore::anchors_for_model_quant`.
 */
export function indexModelQuantAnchors(store) {
  const byQuant = new Map();
  const getOrCreate = (anchor) => {
    const modelQuantId =
      anchor.modelQuantId ??
      canonicalModelQuantId({
        modelId: anchor.modelId,
        backend: anchor.backend,
        tier: anchor.tier,
        transformerVariant: anchor.transformerVariant ?? null,
        decoder: anchor.decoder ?? null,
      });
    let entry = byQuant.get(modelQuantId);
    if (!entry) {
      entry = {
        modelQuantId,
        modelId: anchor.modelId,
        backend: anchor.backend,
        tier: anchor.tier,
        transformerVariant: anchor.transformerVariant ?? null,
        decoder: anchor.decoder ?? null,
        resident: null,
        optimized: null,
        interimSource: null,
      };
      byQuant.set(modelQuantId, entry);
    }
    return entry;
  };

  const isEligible = (anchor) =>
    anchor.overlay == null && anchor.regime !== "lora" && anchor.regime !== "resident_large";

  const isFullyOptimized = (anchor) => {
    if (anchor.anchorRole != null) {
      return anchor.anchorRole === "optimized" || anchor.anchorRole === "resident_and_optimized";
    }
    return (
      anchor.regime === "optimized" ||
      Boolean(
        anchor.measuredRegime?.decodeTiled &&
          anchor.measuredRegime?.transformerWindowed &&
          anchor.measuredRegime?.attentionChunked &&
          anchor.measuredRegime?.staged,
      )
    );
  };

  const isTrueResident = (anchor) => {
    if (anchor.anchorRole != null) {
      return anchor.anchorRole === "resident" || anchor.anchorRole === "resident_and_optimized";
    }
    return (
      anchor.regime === "resident" ||
      Boolean(
        !anchor.measuredRegime?.decodeTiled &&
          !anchor.measuredRegime?.transformerWindowed &&
          !anchor.measuredRegime?.attentionChunked &&
          (!anchor.measuredRegime?.staged ||
            anchor.stagedResidencyUnconditional ||
            anchor.stagedResidencyStructurallyNotApplicable),
      )
    );
  };

  // Match `MemoryAnchorStore::anchors_for_model_quant` precedence exactly:
  // 1. `regimeAnchors` first for `optimized` and `resident`.
  for (const anchor of store?.regimeAnchors ?? []) {
    if (!isEligible(anchor)) continue;
    const entry = getOrCreate(anchor);
    if (entry.optimized === null && isFullyOptimized(anchor)) {
      entry.optimized = anchor;
    }
    if (entry.resident === null && isTrueResident(anchor)) {
      entry.resident = anchor;
    }
  }

  // 2. `anchors` fallback for `optimized` and `resident`, plus `interimSource` (preferring base
  //    anchors, then falling back to `regimeAnchors` such as partial explicit `:optimized` rows).
  const isInterimRow = (anchor) =>
    anchor.anchorRole != null ? anchor.anchorRole === "interim" : !isFullyOptimized(anchor);
  for (const anchor of store?.anchors ?? []) {
    if (!isEligible(anchor)) continue;
    const entry = getOrCreate(anchor);
    if (entry.optimized === null && isFullyOptimized(anchor)) {
      entry.optimized = anchor;
    }
    if (entry.resident === null && isTrueResident(anchor)) {
      entry.resident = anchor;
    }
    if (entry.interimSource === null && isInterimRow(anchor)) {
      entry.interimSource = anchor;
    }
  }
  for (const anchor of store?.regimeAnchors ?? []) {
    if (!isEligible(anchor)) continue;
    const entry = getOrCreate(anchor);
    if (entry.interimSource === null && isInterimRow(anchor)) {
      entry.interimSource = anchor;
    }
  }

  return new Map([...byQuant.entries()].sort(([left], [right]) => compareText(left, right)));
}

/**
 * Compute the canonical two-anchor minimum summary for one model quant, matching
 * `ModelQuantAnchors::minimum_at_anchor_geometry` byte-for-byte.
 */
export function computeModelQuantMinimum(pair) {
  const residentAnchorId = pair.resident?.id ?? null;
  const residentPeakBytes = pair.resident ? measuredPeakBytes(pair.resident) : null;
  const optimizedAnchorId = pair.optimized?.id ?? null;
  const optimizedPeakBytes = pair.optimized ? measuredPeakBytes(pair.optimized) : null;

  if (pair.optimized) {
    let residentDerivedOptimizedBytes = null;
    if (pair.resident && pair.resident.id !== pair.optimized.id && !pair.resident.underivedReason) {
      const derived =
        pair.resident.geometry.frames === 1
          ? deriveD5InterimImageMinimum(
              pair.resident,
              pair.optimized.geometry.width,
              pair.optimized.geometry.height,
            )
          : deriveD5InterimVideoMinimum(
              pair.resident,
              pair.optimized.geometry.width,
              pair.optimized.geometry.height,
              pair.optimized.geometry.frames,
            );
      if (derived) {
        residentDerivedOptimizedBytes = Math.max(
          derived.conditioning,
          derived.denoise,
          derived.decode,
        );
      }
    }
    const residentDerivedGapBytes =
      residentDerivedOptimizedBytes != null
        ? residentDerivedOptimizedBytes - optimizedPeakBytes
        : null;
    const sameGeometryResidentLower =
      pair.resident != null &&
      pair.resident.geometry?.width === pair.optimized.geometry?.width &&
      pair.resident.geometry?.height === pair.optimized.geometry?.height &&
      pair.resident.geometry?.frames === pair.optimized.geometry?.frames &&
      pair.resident.geometry?.fps === pair.optimized.geometry?.fps &&
      residentPeakBytes < optimizedPeakBytes;
    const effectiveMinimumBytes = sameGeometryResidentLower
      ? residentPeakBytes
      : optimizedPeakBytes;
    const effectiveMinimumSourceId = sameGeometryResidentLower
      ? pair.resident.id
      : pair.optimized.id;
    return {
      modelQuantId: pair.modelQuantId,
      modelId: pair.modelId,
      backend: pair.backend,
      tier: pair.tier,
      transformerVariant: pair.transformerVariant,
      decoder: pair.decoder,
      residentAnchorId,
      residentPeakBytes,
      optimizedAnchorId,
      optimizedPeakBytes,
      minimumBytes: effectiveMinimumBytes,
      minimumBasis: "measured",
      minimumSource: `config/memory-anchors.json#${effectiveMinimumSourceId}`,
      residentDerivedOptimizedBytes,
      residentDerivedGapBytes,
    };
  }

  let bestD5 = null;
  for (const candidate of [pair.interimSource, pair.resident]) {
    if (!candidate || candidate.underivedReason) continue;
    const derived =
      candidate.geometry.frames === 1
        ? deriveD5InterimImageMinimum(candidate, candidate.geometry.width, candidate.geometry.height)
        : deriveD5InterimVideoMinimum(
            candidate,
            candidate.geometry.width,
            candidate.geometry.height,
            candidate.geometry.frames,
          );
    if (!derived) continue;
    let candidateMin = Math.min(
      Math.max(derived.conditioning, derived.denoise, derived.decode),
      measuredPeakBytes(candidate),
    );
    if (
      pair.resident != null &&
      pair.resident.geometry?.width === candidate.geometry?.width &&
      pair.resident.geometry?.height === candidate.geometry?.height &&
      pair.resident.geometry?.frames === candidate.geometry?.frames &&
      pair.resident.geometry?.fps === candidate.geometry?.fps
    ) {
      candidateMin = Math.min(candidateMin, residentPeakBytes);
    }
    if (bestD5 == null || candidateMin < bestD5.minimumBytes) {
      bestD5 = { base: candidate, minimumBytes: candidateMin };
    }
  }
  if (bestD5) {
    return {
      modelQuantId: pair.modelQuantId,
      modelId: pair.modelId,
      backend: pair.backend,
      tier: pair.tier,
      transformerVariant: pair.transformerVariant,
      decoder: pair.decoder,
      residentAnchorId,
      residentPeakBytes,
      optimizedAnchorId,
      optimizedPeakBytes,
      minimumBytes: bestD5.minimumBytes,
      minimumBasis: "anchor_derived",
      minimumSource: `config/memory-anchors.json#${bestD5.base.id}`,
      residentDerivedOptimizedBytes: null,
      residentDerivedGapBytes: null,
    };
  }

  return {
    modelQuantId: pair.modelQuantId,
    modelId: pair.modelId,
    backend: pair.backend,
    tier: pair.tier,
    transformerVariant: pair.transformerVariant,
    decoder: pair.decoder,
    residentAnchorId,
    residentPeakBytes,
    optimizedAnchorId,
    optimizedPeakBytes,
    minimumBytes: null,
    minimumBasis: "none",
    minimumSource: null,
    residentDerivedOptimizedBytes: null,
    residentDerivedGapBytes: null,
  };
}
