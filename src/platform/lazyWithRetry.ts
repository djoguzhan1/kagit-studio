import {
  createElement,
  lazy,
  type ComponentProps,
  type ComponentType,
  type LazyExoticComponent,
} from 'react';

export type LazyModuleFactory<T extends ComponentType<any>> = () => Promise<{ default: T }>;

export interface LazyWithRetryOptions {
  /** Delay in ms before a single automatic online retry on transient chunk fetch errors (default: 300ms) */
  retryDelayMs?: number;
}

interface LazyRegistryEntry<T extends ComponentType<any>> {
  factory: LazyModuleFactory<T>;
  retryDelayMs: number;
  inFlight: Promise<{ default: T }> | null;
  resolvedModule: { default: T } | null;
  lazyComponent: LazyExoticComponent<T> | null;
  epoch: number;
  lastFailureAt: number;
}

const DEFAULT_RETRY_DELAY_MS = 300;
const PRELOAD_FAILURE_COOLDOWN_MS = 1_500;

const lazyRegistry = new Map<string, LazyRegistryEntry<ComponentType<any>>>();

/**
 * Classifies network/deployment dynamic-import chunk failures across Chromium, WebKit & Gecko
 * without relying on fragile single-browser error strings.
 */
export function isChunkLoadError(err: unknown): boolean {
  if (!err) return false;
  const name = typeof (err as { name?: unknown }).name === 'string' ? (err as { name: string }).name : '';
  if (name === 'ChunkLoadError') return true;

  const msg =
    typeof err === 'string'
      ? err
      : typeof (err as { message?: unknown }).message === 'string'
        ? (err as { message: string }).message
        : '';
  if (!msg) return false;

  return (
    /failed to fetch dynamically imported module/i.test(msg) ||
    /importing a module script failed/i.test(msg) ||
    /error loading dynamically imported module/i.test(msg) ||
    /dynamically imported module/i.test(msg) ||
    /unable to preload css/i.test(msg) ||
    /loading (?:css )?chunk [\w-]+ failed/i.test(msg) ||
    /mime type.*text\/html.*not a valid javascript/i.test(msg) ||
    /expected a javascript-or-wasm module script/i.test(msg)
  );
}

function isOnlineForAutoRetry(): boolean {
  try {
    return typeof navigator === 'undefined' || navigator.onLine !== false;
  } catch {
    return true;
  }
}

function delayMs(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

function getOrCreateEntry<T extends ComponentType<any>>(
  moduleKey: string,
  factory: LazyModuleFactory<T>,
  retryDelayMs: number
): LazyRegistryEntry<T> {
  const existing = lazyRegistry.get(moduleKey) as LazyRegistryEntry<T> | undefined;
  if (existing) {
    existing.factory = factory;
    existing.retryDelayMs = retryDelayMs;
    return existing;
  }
  const created: LazyRegistryEntry<T> = {
    factory,
    retryDelayMs,
    inFlight: null,
    resolvedModule: null,
    lazyComponent: null,
    epoch: 0,
    lastFailureAt: 0,
  };
  lazyRegistry.set(moduleKey, created as unknown as LazyRegistryEntry<ComponentType<any>>);
  return created;
}

function loadEntryModule<T extends ComponentType<any>>(
  entry: LazyRegistryEntry<T>
): Promise<{ default: T }> {
  if (entry.resolvedModule) {
    return Promise.resolve(entry.resolvedModule);
  }
  if (entry.inFlight) {
    return entry.inFlight;
  }

  const startEpoch = entry.epoch;
  const runPromise = (async () => {
    try {
      return await entry.factory();
    } catch (firstErr) {
      if (isOnlineForAutoRetry() && isChunkLoadError(firstErr) && entry.retryDelayMs > 0) {
        await delayMs(entry.retryDelayMs);
        if (entry.epoch === startEpoch && isOnlineForAutoRetry()) {
          return await entry.factory();
        }
      }
      throw firstErr;
    }
  })().then(
    (mod) => {
      if (entry.epoch === startEpoch) {
        entry.resolvedModule = mod;
        entry.inFlight = null;
        entry.lazyComponent = null;
        entry.lastFailureAt = 0;
      }
      return mod;
    },
    (err) => {
      if (entry.epoch === startEpoch) {
        // Evict the rejected in-flight Promise immediately, while keeping `entry.lazyComponent`
        // intact in its Rejected state so React <Suspense> synchronously throws `err` up to
        // <ModalErrorBoundary> / <WorkspaceErrorBoundary> on re-render (0 infinite retry storm!).
        entry.inFlight = null;
        entry.lastFailureAt = Date.now();
      }
      throw err;
    }
  );

  entry.inFlight = runPromise;
  return runPromise;
}

/**
 * Clears any rejected/in-flight lazy wrapper for `moduleKey` so the next render or retry button click
 * constructs a fresh `React.lazy` instance and re-invokes `factory()`.
 */
export function resetLazyModule(
  moduleKey: string,
  options?: { dropResolved?: boolean }
): void {
  const entry = lazyRegistry.get(moduleKey);
  if (!entry) return;
  entry.epoch += 1;
  entry.inFlight = null;
  entry.lazyComponent = null;
  entry.lastFailureAt = 0;
  if (options?.dropResolved) {
    entry.resolvedModule = null;
  }
}

/**
 * Resets all registered lazy modules (used by root recovery actions).
 */
export function resetAllLazyModules(options?: { dropResolved?: boolean }): void {
  for (const key of lazyRegistry.keys()) {
    resetLazyModule(key, options);
  }
}

/**
 * Non-throwing hover/idle preloader: warms a registered `moduleKey` in the background,
 * swallows offline/chunk rejections (0 UnhandledRejection), and throttles repeated failed hovers.
 */
export function preloadLazyModule(moduleKey: string): Promise<boolean> {
  const entry = lazyRegistry.get(moduleKey);
  if (!entry) return Promise.resolve(false);
  if (entry.resolvedModule) return Promise.resolve(true);
  if (
    entry.lastFailureAt > 0 &&
    Date.now() - entry.lastFailureAt < PRELOAD_FAILURE_COOLDOWN_MS &&
    !isOnlineForAutoRetry()
  ) {
    return Promise.resolve(false);
  }
  return loadEntryModule(entry).then(
    () => true,
    () => false
  );
}

/**
 * Drop-in, poison-proof replacement for `React.lazy`:
 * - Preserves `React.lazy` Rejected state across Suspense error propagation so granular
 *   `<ModalErrorBoundary>` / `<WorkspaceErrorBoundary>` catch failures deterministically.
 * - Evicts poisoned `React.lazy` wrappers cleanly via `resetLazyModule(moduleKey)` on retry/close.
 * - Performs 1 fast 300ms online retry on transient fetch hiccups.
 * - Renders synchronously with zero Suspense overhead once the module has resolved.
 */
export function lazyWithRetry<T extends ComponentType<any>>(
  moduleKey: string,
  factory: LazyModuleFactory<T>,
  options?: LazyWithRetryOptions
): ComponentType<ComponentProps<T>> {
  const retryDelayMs = options?.retryDelayMs ?? DEFAULT_RETRY_DELAY_MS;
  const entry = getOrCreateEntry(moduleKey, factory, retryDelayMs);

  function RetryableLazyWrapper(props: ComponentProps<T>) {
    if (entry.resolvedModule) {
      return createElement(entry.resolvedModule.default, props);
    }
    if (!entry.lazyComponent) {
      entry.lazyComponent = lazy(() => loadEntryModule(entry));
    }
    return createElement(entry.lazyComponent, props);
  }

  RetryableLazyWrapper.displayName = `LazyWithRetry(${moduleKey})`;
  return RetryableLazyWrapper;
}
