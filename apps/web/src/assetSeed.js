// Each generated image may have its own seed in addition to the batch's shared seed.
export function assetSeed(asset) {
  return asset?.recipe?.seed ?? asset?.generationSet?.recipe?.seed ?? null;
}
