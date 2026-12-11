import { useCallback, useLayoutEffect, useState } from "react";

// Windowing shared by the caption grid (DatasetCaptionWindow) and the Training extras table:
// measured heights keyed by item id, a measuring effect per mounted element, and a binary row
// lookup over cumulative row offsets.

// The controls Tab walks through; Tab off the last one of the last mounted item mounts the next.
export const FOCUSABLE_CONTROLS = "button:not([disabled]), textarea:not([disabled]), input:not([disabled]):not([hidden]), select:not([disabled])";

export function useMeasuredHeights() {
  const [heights, setHeights] = useState(() => new Map());
  const measure = useCallback((id, height) => {
    if (!Number.isFinite(height) || height <= 0) return;
    const rounded = Math.ceil(height);
    setHeights((current) => {
      if (current.get(id) === rounded) return current;
      const next = new Map(current);
      next.set(id, rounded);
      return next;
    });
  }, []);
  return [heights, measure];
}

// Reports `ref`'s height under `id` now and whenever it resizes. No `onMeasure`, no measuring.
export function useMeasuredElement(ref, id, onMeasure) {
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element || !onMeasure) return;
    const measure = () => onMeasure(id, element.getBoundingClientRect().height);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [ref, id, onMeasure]);
}

// The row whose span holds `top`, given ascending row start offsets plus the end offset. Binary
// lookup stays cheap for a dataset with thousands of items.
export function rowAtOffset(offsets, top) {
  let low = 0;
  let high = offsets.length - 2;
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    if (offsets[middle] <= top) low = middle;
    else high = middle - 1;
  }
  return Math.max(0, low);
}
