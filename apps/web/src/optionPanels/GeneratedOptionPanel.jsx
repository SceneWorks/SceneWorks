import React from "react";
import { evaluatePredicate } from "./predicates.js";
import { GeneratedOptionControl } from "./GeneratedOptionControl.jsx";

/**
 * Shared generated-panel engine driven by `OptionSpec` metadata from `optionPanelSchema.json`.
 *
 * Each descriptor in `items` is one of:
 * - `{ id, visible?, skipPredicate?, binding }` — looks up `OptionSpec` by `id`, evaluates
 *   `spec.appliesWhen` against `context` (and `visible` if supplied), and renders via
 *   `<GeneratedOptionControl>` (primitives + enumerated custom renderers).
 * - `{ key, render }` — structural chrome or non-option notice interleaved in the grid
 *   (e.g. update notices, download status banners, group headings) so CSS grid placement
 *   stays identical.
 */
export function GeneratedOptionPanel({
  registry,
  items = [],
  context = {},
  customRenderers,
  components,
  validationSummary,
  effectSetters,
  className,
  as: Container = "div",
}) {
  const rendered = items.map((item, index) => {
    if (!item) return null;
    if (typeof item.render === "function") {
      if (item.visible === false) return null;
      return <React.Fragment key={item.key ?? `slot-${index}`}>{item.render()}</React.Fragment>;
    }

    const spec = registry.require(item.id);
    if (item.visible === false) return null;
    if (!item.skipPredicate && !evaluatePredicate(spec.appliesWhen, context)) {
      return null;
    }

    return (
      <React.Fragment key={item.key ?? spec.id}>
        <GeneratedOptionControl
          binding={item.binding}
          components={components}
          ctx={context}
          customRenderers={customRenderers}
          effectSetters={effectSetters}
          spec={spec}
          validationSummary={validationSummary}
        />
      </React.Fragment>
    );
  });

  if (Container === React.Fragment) {
    return <>{rendered}</>;
  }
  return <Container className={className}>{rendered}</Container>;
}
