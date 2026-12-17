// The shortest decimal whose f32 value equals `value`'s; anything that is not a finite number is
// returned unchanged for the resolver to refuse. Engine knobs are f32, so a recorded value is shown
// as the decimal the user would have typed rather than its f64 widening.
export function f32Decimal(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return value;
  const target = Math.fround(value);
  for (let digits = 1; digits <= 17; digits += 1) {
    const candidate = Number(value.toPrecision(digits));
    if (Math.fround(candidate) === target) return candidate;
  }
  return value;
}
