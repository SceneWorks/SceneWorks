import React from "react";
import { AdvancedSection } from "../components/AdvancedSection.jsx";
import { invalidProps } from "../validation/Validation.jsx";
import { applyOptionEffects } from "./effects.js";
import { resolveCustomRenderer } from "./customRenderers.js";

function resolvedTooltip(spec, binding) {
  if ("tooltip" in binding) return binding.tooltip || undefined;
  return spec?.ui?.tooltip || undefined;
}

function resolvedPlaceholder(spec, binding) {
  if ("placeholder" in binding) return binding.placeholder ?? undefined;
  return spec?.ui?.placeholder || undefined;
}

function resolvedBound(bindingValue, specValue) {
  if (bindingValue !== undefined) return bindingValue;
  return specValue ?? undefined;
}

const REQUEST_KIND_PREFIX =
  /^(?:image|video|audio|character|characterTest|training|document|interleave|vector|vectorPrompt|videoUpscale|promptRefine|vqa|yue2|yue2Version)\./;

function wirePath(spec) {
  if (!spec?.id) return spec?.key;
  if (spec.id.startsWith("advanced.")) return spec.id;
  return spec.id.replace(REQUEST_KIND_PREFIX, "");
}

function resolveValidationFields(spec, binding) {
  if (binding.validationField !== undefined) {
    if (Array.isArray(binding.validationField)) {
      return binding.validationField.filter(Boolean);
    }
    return binding.validationField ? [binding.validationField] : [];
  }
  const candidates = [];
  for (const field of [spec?.id, wirePath(spec), spec?.key]) {
    if (field && !candidates.includes(field)) {
      candidates.push(field);
    }
  }
  return candidates;
}

function resolveInvalidAttrs(validationSummary, fields) {
  if (!validationSummary || !fields.length) return {};
  for (const field of fields) {
    const attrs = invalidProps(validationSummary, field);
    if (attrs["aria-invalid"]) return attrs;
  }
  return {};
}

/**
 * Shared disclosure wrapper for generated option panels.
 * Enforces OPT-5: disclosures ALWAYS default collapsed (`defaultOpen = false`).
 *
 * Supports two presentation variants:
 * - `variant = "details"` (default): native `<details><summary>` disclosure.
 * - `variant = "section"`: canonical page-frame `.advanced-section` disclosure whose body
 *   unmounts while collapsed (preserving `.advanced-section-toggle` / `aria-expanded` contracts).
 */
export function GeneratedOptionDisclosure({
  ariaLabel,
  variant = "details",
  summary,
  label,
  hint,
  actions,
  leading,
  summaryClassName,
  summaryTitle,
  className,
  open,
  defaultOpen = false,
  onToggle,
  children,
}) {
  const controlled = open !== undefined;
  const [uncontrolledOpen, setUncontrolledOpen] = React.useState(Boolean(defaultOpen));
  const isOpen = controlled ? Boolean(open) : uncontrolledOpen;

  if (variant === "section") {
    const toggle = () => {
      if (!controlled) setUncontrolledOpen((prev) => !prev);
      onToggle?.();
    };
    return (
      <AdvancedSection
        actions={actions}
        className={className}
        hint={hint}
        label={summary ?? label ?? "Advanced"}
        leading={leading}
        onToggle={toggle}
        open={isOpen}
      >
        {children}
      </AdvancedSection>
    );
  }

  return (
    <details
      aria-label={ariaLabel}
      className={className}
      open={controlled ? open : defaultOpen ? true : undefined}
      onToggle={onToggle}
    >
      <summary className={summaryClassName} title={summaryTitle}>
        {summary}
      </summary>
      {children}
    </details>
  );
}

/**
 * Renders one option control driven by an `OptionSpec` from `optionPanelSchema.json`.
 * Preserves exact DOM structure, labels, accessibility attributes, bounds, tooltips,
 * validation highlighting (`invalidProps`), and declared side effects.
 */
export function GeneratedOptionControl({
  spec,
  binding = {},
  ctx,
  customRenderers,
  components,
  validationSummary,
  effectSetters,
}) {
  if (!spec) return null;

  const renderer = binding.renderer ?? spec.ui?.renderer ?? "text";
  const label = binding.label ?? spec.ui?.label ?? spec.key;
  const tooltip = resolvedTooltip(spec, binding);
  const disabled = Boolean(binding.disabled);
  const validationFields = resolveValidationFields(spec, binding);
  const invalidAttrs = binding.invalid ?? resolveInvalidAttrs(validationSummary, validationFields);

  const handleChange = (nextValue) => {
    binding.onChange?.(nextValue);
    if (effectSetters && spec.effects?.length) {
      applyOptionEffects(spec, nextValue, effectSetters);
    }
  };

  // Presentation adapters for Simple Studio primitive controls (Chips / SheetSelect)
  // injected by the Simple shell so studioParts.jsx stays isolated to the Simple chunk.
  if (renderer === "sheetSelect" && components?.SheetSelect) {
    const SheetSelect = components.SheetSelect;
    return (
      <>
        <SheetSelect
          disabled={disabled}
          kind={binding.kind}
          label={label}
          onSelect={handleChange}
          options={binding.options ?? []}
          title={binding.title}
          value={binding.value}
        />
        {binding.after ?? null}
      </>
    );
  }
  if (renderer === "chips" && components?.Chips) {
    const Chips = components.Chips;
    return (
      <>
        <Chips
          ariaLabel={binding.ariaLabel}
          capped={binding.capped}
          label={label}
          onChange={handleChange}
          options={binding.options ?? []}
          value={binding.value}
        />
        {binding.after ?? null}
      </>
    );
  }

  // Enumerated custom renderer delegation (OPT-5)
  const CustomComponent = resolveCustomRenderer(renderer, customRenderers);
  if (CustomComponent) {
    return (
      <CustomComponent
        spec={spec}
        binding={binding}
        ctx={ctx}
        label={label}
        tooltip={tooltip}
        disabled={disabled}
        invalidProps={invalidAttrs}
        onChange={handleChange}
      />
    );
  }

  // Primitive: checkbox / toggle
  if (renderer === "checkbox" || renderer === "toggle") {
    const input = (
      <input
        aria-label={binding.ariaLabel}
        checked={Boolean(binding.value)}
        className={binding.inputClassName}
        disabled={disabled}
        id={binding.id}
        onChange={(event) => handleChange(event.target.checked, event)}
        type="checkbox"
        {...invalidAttrs}
        {...binding.inputProps}
      />
    );
    return (
      <>
        <label className={binding.className ?? "checkline"} title={tooltip}>
          {input}
          {binding.labelNode ?? label}
          {binding.labelSuffix ?? null}
        </label>
        {binding.after ?? null}
      </>
    );
  }

  // Primitive: radioGroup
  if (renderer === "radioGroup") {
    const options = binding.options ?? [];
    const radios = options.map((option) => {
      const optValue = typeof option === "object" && option !== null ? option.value : option;
      const optLabel =
        typeof option === "object" && option !== null
          ? (option.label ?? String(optValue))
          : String(optValue);
      const optDisabled =
        typeof option === "object" && option !== null ? Boolean(option.disabled) : false;
      const checked = binding.value === optValue;
      const input = (
        <input
          checked={checked}
          disabled={disabled || optDisabled}
          name={binding.name ?? spec.id}
          onChange={() => handleChange(optValue)}
          type="radio"
          {...invalidAttrs}
        />
      );
      if (typeof binding.renderOption === "function") {
        return (
          <React.Fragment key={String(optValue)}>
            {binding.renderOption({ option, checked, disabled: disabled || optDisabled, input })}
          </React.Fragment>
        );
      }
      return (
        <label
          className={binding.optionClassName ?? "checkline"}
          key={String(optValue)}
          title={typeof option === "object" && option !== null ? option.tooltip : undefined}
        >
          {input}
          {optLabel}
        </label>
      );
    });

    if (binding.as === "fieldset") {
      return (
        <fieldset className={binding.className} disabled={disabled}>
          <legend>{binding.labelNode ?? label}</legend>
          {radios}
        </fieldset>
      );
    }
    return (
      <div
        aria-label={binding.ariaLabel ?? label}
        className={binding.className}
        role="radiogroup"
      >
        {radios}
      </div>
    );
  }

  // Primitive: select / oneOf
  if (renderer === "select") {
    const options = binding.options ?? [];
    const select = (
      <select
        aria-label={binding.ariaLabel}
        className={binding.inputClassName}
        disabled={disabled}
        id={binding.id}
        onChange={(event) => {
          const raw = event.target.value;
          const next = binding.parse ? binding.parse(raw) : raw;
          handleChange(next, event);
        }}
        value={binding.value ?? ""}
        {...invalidAttrs}
        {...binding.inputProps}
      >
        {binding.leadingOptions ?? null}
        {options.map((option) => {
          const optValue = typeof option === "object" && option !== null ? option.value : option;
          const optLabel =
            typeof option === "object" && option !== null
              ? (option.label ?? String(optValue))
              : (binding.optionLabels?.[option] ?? String(option));
          const optDisabled = typeof option === "object" && option !== null ? Boolean(option.disabled) : false;
          return (
            <option disabled={optDisabled} key={String(optValue)} value={optValue}>
              {optLabel}
            </option>
          );
        })}
        {binding.trailingOptions ?? null}
      </select>
    );

    if (binding.layout === "field") {
      return (
        <>
          <div className={binding.className ?? "su-field"}>
            <label htmlFor={binding.id}>{binding.labelNode ?? label}</label>
            {select}
            {binding.hint ?? null}
            {binding.error ? <span className="field-hint" role="alert">{binding.error}</span> : null}
          </div>
          {binding.after ?? null}
        </>
      );
    }

    return (
      <>
        <label className={binding.className} title={tooltip}>
          {binding.labelNode ?? label}
          {select}
          {binding.hint ?? null}
          {binding.error ? <span className="field-hint" role="alert">{binding.error}</span> : null}
        </label>
        {binding.after ?? null}
      </>
    );
  }

  // Primitive: range slider
  if (renderer === "range") {
    const min = resolvedBound(binding.min, spec.ui?.min);
    const max = resolvedBound(binding.max, spec.ui?.max);
    const step = resolvedBound(binding.step, spec.ui?.step);
    const ariaLabel = binding.ariaLabel ?? (binding.layout === "field" && !binding.id ? label : undefined);
    const input = (
      <input
        aria-label={ariaLabel}
        className={binding.inputClassName}
        disabled={disabled}
        id={binding.id}
        max={max}
        min={min}
        onChange={(event) => {
          const raw = event.target.value;
          const next = binding.parse ? binding.parse(raw) : Number(raw);
          handleChange(next, event);
        }}
        step={step}
        type="range"
        value={binding.value ?? ""}
        {...invalidAttrs}
        {...binding.inputProps}
      />
    );
    const valueNode =
      binding.valueDisplay !== undefined ? (
        <span className={binding.valueClassName}>{binding.valueDisplay}</span>
      ) : null;

    if (binding.layout === "field") {
      const labelEl = binding.id ? (
        <label htmlFor={binding.id}>{binding.labelNode ?? label}</label>
      ) : (
        binding.labelNode ?? <span>{label}</span>
      );
      return (
        <>
          <div className={binding.className ?? "su-field"} title={tooltip}>
            {binding.rowClassName ? (
              <div className={binding.rowClassName}>
                {labelEl}
                {input}
                {valueNode}
              </div>
            ) : (
              <>
                {labelEl}
                {input}
                {valueNode}
              </>
            )}
            {binding.hint ?? null}
            {binding.error ? <span className="field-hint" role="alert">{binding.error}</span> : null}
          </div>
          {binding.after ?? null}
        </>
      );
    }

    return (
      <>
        <label className={binding.className} title={tooltip}>
          {binding.labelNode ?? label}
          {input}
          {valueNode}
          {binding.hint ?? null}
          {binding.error ? <span className="field-hint" role="alert">{binding.error}</span> : null}
        </label>
        {binding.after ?? null}
      </>
    );
  }

  // Primitive: textarea
  if (renderer === "textarea") {
    const placeholder = resolvedPlaceholder(spec, binding);
    const textarea = (
      <textarea
        aria-label={binding.ariaLabel}
        className={binding.inputClassName}
        disabled={disabled}
        id={binding.id}
        onChange={(event) => handleChange(event.target.value, event)}
        placeholder={placeholder}
        value={binding.value ?? ""}
        {...invalidAttrs}
        {...binding.inputProps}
      />
    );

    if (binding.layout === "field") {
      return (
        <>
          <div className={binding.className ?? "su-field"}>
            <label htmlFor={binding.id}>{binding.labelNode ?? label}</label>
            {textarea}
            {binding.hint ?? null}
            {binding.error ? <span className="field-hint" role="alert">{binding.error}</span> : null}
          </div>
          {binding.after ?? null}
        </>
      );
    }

    return (
      <>
        <label className={binding.className} title={tooltip}>
          {binding.labelNode ?? label}
          {textarea}
          {binding.hint ?? null}
          {binding.error ? <span className="field-hint" role="alert">{binding.error}</span> : null}
        </label>
        {binding.after ?? null}
      </>
    );
  }

  // Primitive: number / integer / text / numberPair fallback
  const inputType = binding.inputType ?? (renderer === "number" ? "number" : "text");
  const min = resolvedBound(binding.min, spec.ui?.min);
  const max = resolvedBound(binding.max, spec.ui?.max);
  const step = resolvedBound(binding.step, spec.ui?.step);
  const placeholder = resolvedPlaceholder(spec, binding);

  const input = (
    <input
      aria-label={binding.ariaLabel}
      className={binding.inputClassName}
      disabled={disabled}
      id={binding.id}
      max={max}
      min={min}
      onChange={(event) => {
        const raw = event.target.value;
        const next = binding.parse ? binding.parse(raw) : raw;
        handleChange(next, event);
      }}
      placeholder={placeholder}
      step={step}
      title={binding.inputTitle}
      type={inputType}
      value={binding.value ?? ""}
      {...invalidAttrs}
      {...binding.inputProps}
    />
  );

  if (binding.layout === "field") {
    return (
      <>
        <div className={binding.className ?? "su-field"}>
          <label htmlFor={binding.id}>{binding.labelNode ?? label}</label>
          {input}
          {binding.hint ?? null}
          {binding.error ? <span className="field-hint" role="alert">{binding.error}</span> : null}
        </div>
        {binding.after ?? null}
      </>
    );
  }

  return (
    <>
      <label className={binding.className} title={tooltip}>
        {binding.labelNode ?? label}
        {input}
        {binding.hint ?? null}
        {binding.error ? <span className="field-hint" role="alert">{binding.error}</span> : null}
      </label>
      {binding.after ?? null}
    </>
  );
}
