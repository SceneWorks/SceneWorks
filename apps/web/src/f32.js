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

// The bounds compare in f32: the worker records each scale as an f32, so a replayed 0.01 comes back
// as 0.009999999776482582 and must still sit inside [0.01, …] — while a truly out-of-range value,
// which differs at f32 precision, is still refused.
export const withinF32Bounds = (value, min, max) =>
  Math.fround(value) >= Math.fround(min) && Math.fround(value) <= Math.fround(max);
