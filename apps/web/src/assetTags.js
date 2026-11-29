export function normalizeTagInput(value) {
  return String(value ?? "").trim().toLowerCase();
}

export function parseAssetTags(value) {
  return [...new Set(value.split(",").map(normalizeTagInput).filter(Boolean))];
}
