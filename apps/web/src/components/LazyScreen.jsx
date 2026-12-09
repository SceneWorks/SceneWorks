import { isSettingsRefusal, SettingsRefusal } from "./SettingsRefusal.jsx";
import React, { useState } from "react";
import { Modal } from "./Modal.jsx";

const pendingScreenImports = new Set();

export async function waitForLazyScreenImports() {
  while (pendingScreenImports.size) {
    await Promise.allSettled([...pendingScreenImports]);
    await Promise.resolve();
  }
}

// `className` puts an interaction's loading and failure notices where the loaded control would sit.
const interactionBoundaryClass = (className) => ["lazy-interaction-boundary", className].filter(Boolean).join(" ");

/** The compact "could not be loaded" notice of an interaction whose code failed to load or render. */
export function InteractionLoadError({ className, label, onRetry }) {
  return (
    <div className={interactionBoundaryClass(className)} role="alert">
      <span>{label} could not be loaded.</span>
      <button onClick={onRetry} type="button">
        Try again
      </button>
    </div>
  );
}

export class LazyLoadErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  render() {
    if (!this.state.error) {
      return this.props.children;
    }

    if (isSettingsRefusal(this.state.error)) {
      return <SettingsRefusal error={this.state.error} />;
    }

    if (this.props.interaction) {
      if (this.props.onClose) {
        return <InteractionModal label={this.props.label} onClose={this.props.onClose} onRetry={this.props.onRetry} />;
      }
      return (
        <InteractionLoadError className={this.props.className} label={this.props.label} onRetry={this.props.onRetry} />
      );
    }

    return (
      <section className="page-frame lazy-screen-boundary" role="alert">
        <h2>{this.props.label} could not be loaded</h2>
        <p>The screen bundle did not finish loading. Check the connection and try again.</p>
        <button onClick={this.props.onRetry} type="button">
          Retry
        </button>
      </section>
    );
  }
}

function ScreenLoading({ label }) {
  return (
    <section
      aria-busy="true"
      aria-live="polite"
      className="page-frame lazy-screen-boundary"
      role="status"
    >
      Loading {label}…
    </section>
  );
}

function InteractionLoading({ className, label }) {
  return (
    <span aria-busy="true" aria-live="polite" className={interactionBoundaryClass(className)} role="status">
      Loading {label}…
    </span>
  );
}

function InteractionModal({ label, onClose, onRetry }) {
  return (
    <Modal className="lazy-interaction-modal" label={label} onClose={onClose}>
      <div className="lazy-interaction-boundary">
        {onRetry ? (
          <>
            <span role="alert">{label} could not be loaded.</span>
            <button onClick={onRetry} type="button">Try again</button>
          </>
        ) : (
          <span role="status">Loading {label}…</span>
        )}
        <button onClick={onClose} type="button">Close</button>
      </div>
    </Modal>
  );
}

/** Run a dynamic import that `waitForLazyScreenImports` waits for, like the lazy screens'. */
export async function trackedLazyImport(importModule) {
  const request = importModule();
  pendingScreenImports.add(request);
  try {
    return await request;
  } finally {
    pendingScreenImports.delete(request);
  }
}

/**
 * `React.lazy` over `exportName` of a dynamic import that `waitForLazyScreenImports` waits for.
 *
 * Use this for every in-screen lazy component, not only route screens. A bare
 * `React.lazy(() => import(...))` is invisible to `waitForLazyScreenImports`, so a test that settles
 * lazy imports races the chunk load and fails when the runner is slow.
 */
export function trackedLazy(importComponent, exportName = "default") {
  return React.lazy(async () => {
    const module = await trackedLazyImport(importComponent);
    const component = module[exportName];
    if (!component) {
      throw new Error(`Lazy module does not export ${exportName}`);
    }
    return { default: component };
  });
}

/**
 * Build a retryable React.lazy boundary around a named screen export.
 *
 * Keeping lazy component creation inside this wrapper lets Retry invoke the
 * import function again after a transient chunk-load failure. The wrapper
 * remains mounted inside App's keep-alive panes, so successful screens retain
 * their existing local state across navigation.
 */
export function lazyScreen(importScreen, exportName, label) {
  const createLazyComponent = () => trackedLazy(importScreen, exportName);

  function LazyScreen(props) {
    const [{ attempt, Screen }, setLoadState] = useState(() => ({
      attempt: 0,
      Screen: createLazyComponent(),
    }));
    const retry = () =>
      setLoadState((current) => ({
        attempt: current.attempt + 1,
        Screen: createLazyComponent(),
      }));

    return (
      <LazyLoadErrorBoundary
        key={attempt}
        label={label}
        onRetry={retry}
      >
        <React.Suspense fallback={<ScreenLoading label={label} />}>
          <Screen {...props} />
        </React.Suspense>
      </LazyLoadErrorBoundary>
    );
  }

  LazyScreen.displayName = `Lazy${exportName}`;
  return LazyScreen;
}

/** Build a compact retryable lazy boundary for controls that appear only after an interaction. */
export function lazyInteraction(importComponent, exportName, label, { modal = false, className } = {}) {
  const createLazyComponent = () => trackedLazy(importComponent, exportName);

  function LazyInteraction(props) {
    const onClose = modal ? props.onClose : null;
    const [{ attempt, Component }, setLoadState] = useState(() => ({
      attempt: 0,
      Component: createLazyComponent(),
    }));
    const retry = () =>
      setLoadState((current) => ({
        attempt: current.attempt + 1,
        Component: createLazyComponent(),
      }));

    return (
      <LazyLoadErrorBoundary
        className={className}
        interaction
        key={attempt}
        label={label}
        onClose={onClose}
        onRetry={retry}
      >
        <React.Suspense fallback={onClose
          ? <InteractionModal label={label} onClose={onClose} />
          : <InteractionLoading className={className} label={label} />}>
          <Component {...props} />
        </React.Suspense>
      </LazyLoadErrorBoundary>
    );
  }

  LazyInteraction.displayName = `Lazy${exportName}`;
  return LazyInteraction;
}
