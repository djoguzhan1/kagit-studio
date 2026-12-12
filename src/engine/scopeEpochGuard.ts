import { toUserVaultScope, type VaultScope } from '../types/studio';

export { toUserVaultScope, type VaultScope };

export type ScopeEpochTicketKind = 'scope' | 'nav' | 'scene';

export type SessionPurgeHook = (
  prevScope: VaultScope,
  nextScope: VaultScope
) => void | Promise<void>;

export type CanvasPurgeReason =
  | 'auth-scope'
  | 'navigation'
  | 'scene'
  | 'phase-teardown'
  | 'jetsam-pressure'
  | 'manual';

export interface CanvasPurgeContext {
  readonly reason: CanvasPurgeReason;
  readonly activeScope: VaultScope;
  readonly authEpoch: number;
  readonly navEpoch: number;
  readonly sceneEpoch: number;
}

export type CanvasPurgeHook = (ctx: CanvasPurgeContext) => void | Promise<void>;

export interface ScopeEpochSnapshot {
  readonly activeScope: VaultScope;
  readonly authEpoch: number;
  readonly navEpoch: number;
  readonly sceneEpoch: number;
  readonly vaultGeneration: number;
  readonly scopeAbort: AbortController;
  readonly navAbort: AbortController;
  readonly sceneAbort: AbortController;
  readonly scopeSignal: AbortSignal;
  readonly navSignal: AbortSignal;
  readonly sceneSignal: AbortSignal;
}

export interface ScopeEpochTicket {
  readonly kind: ScopeEpochTicketKind;
  readonly activeScope: VaultScope;
  readonly authEpoch: number;
  readonly navEpoch: number;
  readonly sceneEpoch: number;
  readonly vaultGeneration: number;
  readonly signal: AbortSignal;
  isCurrentScope(): boolean;
  isCurrentNav(): boolean;
  isCurrentScene(): boolean;
  isCurrentVault(): boolean;
  assertCurrentScope(): void;
}

export class StaleScopeEpochError extends Error {
  readonly code = 'STALE_SCOPE_EPOCH' as const;
  readonly ticketScope: VaultScope;
  readonly currentScope: VaultScope;
  readonly ticketAuthEpoch: number;
  readonly currentAuthEpoch: number;

  constructor(
    ticketScope: VaultScope,
    ticketAuthEpoch: number,
    currentScope: VaultScope,
    currentAuthEpoch: number
  ) {
    super(
      `Stale scope epoch ticket (${ticketScope}@${ticketAuthEpoch} !== ${currentScope}@${currentAuthEpoch})`
    );
    this.name = 'StaleScopeEpochError';
    this.ticketScope = ticketScope;
    this.ticketAuthEpoch = ticketAuthEpoch;
    this.currentScope = currentScope;
    this.currentAuthEpoch = currentAuthEpoch;
  }
}

export interface ScopeEpochController {
  getSnapshot(): ScopeEpochSnapshot;
  issueTicket(kind?: ScopeEpochTicketKind): ScopeEpochTicket;
  /** Alias for `issueTicket` supporting call-sites using capture semantics */
  captureTicket(kind?: ScopeEpochTicketKind): ScopeEpochTicket;
  advanceAuthScope(nextScope: VaultScope): ScopeEpochSnapshot;
  /** Alias for `advanceAuthScope` */
  transitionScope(nextScope: VaultScope): ScopeEpochSnapshot;
  advanceNavigation(): ScopeEpochSnapshot;
  advanceScene(): ScopeEpochSnapshot;
  bumpVaultGeneration(): number;
  isScopeCurrent(ticket: Pick<ScopeEpochTicket, 'activeScope' | 'authEpoch'>): boolean;
  isNavCurrent(ticket: Pick<ScopeEpochTicket, 'activeScope' | 'authEpoch' | 'navEpoch'>): boolean;
  isSceneCurrent(
    ticket: Pick<ScopeEpochTicket, 'activeScope' | 'authEpoch' | 'navEpoch' | 'sceneEpoch'>
  ): boolean;
  isVaultCurrent(
    ticket: Pick<ScopeEpochTicket, 'activeScope' | 'authEpoch' | 'vaultGeneration'>
  ): boolean;
  registerSessionPurgeHook(fn: SessionPurgeHook): () => void;
  runSessionPurgeHooks(prevScope: VaultScope, nextScope: VaultScope): Promise<void>;
  registerCanvasPurgeHook(fn: CanvasPurgeHook): () => void;
  runCanvasPurgeHooks(reason?: CanvasPurgeReason): Promise<void>;
  getPurgeHookCounts(): { session: number; canvas: number };
  resetForTests(initialScope?: VaultScope): ScopeEpochSnapshot;
}

function safeAbort(controller: AbortController, reason: string): void {
  try {
    if (!controller.signal.aborted) {
      controller.abort(reason);
    }
  } catch {
    // Never let an external abort listener crash an epoch transition
  }
}

/**
 * Creates an isolated 5-axis scope & epoch controller (`activeScope`, `authEpoch`,
 * `navEpoch`, `sceneEpoch`, `vaultGeneration`) with hierarchical `AbortController`
 * cancellation and fault-isolated session purge hooks (`Tarjan SCC = 0`, Rank 0).
 */
export function createScopeEpochController(initialScope: VaultScope = 'guest'): ScopeEpochController {
  let activeScope: VaultScope = toUserVaultScope(initialScope);
  let authEpoch = 0;
  let navEpoch = 0;
  let sceneEpoch = 0;
  let vaultGeneration = 0;

  let scopeAbort = new AbortController();
  let navAbort = new AbortController();
  let sceneAbort = new AbortController();

  const purgeHooks = new Set<SessionPurgeHook>();
  const canvasPurgeHooks = new Set<CanvasPurgeHook>();

  function getSnapshot(): ScopeEpochSnapshot {
    return {
      activeScope,
      authEpoch,
      navEpoch,
      sceneEpoch,
      vaultGeneration,
      scopeAbort,
      navAbort,
      sceneAbort,
      scopeSignal: scopeAbort.signal,
      navSignal: navAbort.signal,
      sceneSignal: sceneAbort.signal,
    };
  }

  function isScopeCurrent(ticket: Pick<ScopeEpochTicket, 'activeScope' | 'authEpoch'>): boolean {
    return activeScope === ticket.activeScope && authEpoch === ticket.authEpoch;
  }

  function isNavCurrent(
    ticket: Pick<ScopeEpochTicket, 'activeScope' | 'authEpoch' | 'navEpoch'>
  ): boolean {
    return isScopeCurrent(ticket) && navEpoch === ticket.navEpoch;
  }

  function isSceneCurrent(
    ticket: Pick<ScopeEpochTicket, 'activeScope' | 'authEpoch' | 'navEpoch' | 'sceneEpoch'>
  ): boolean {
    return isNavCurrent(ticket) && sceneEpoch === ticket.sceneEpoch;
  }

  function isVaultCurrent(
    ticket: Pick<ScopeEpochTicket, 'activeScope' | 'authEpoch' | 'vaultGeneration'>
  ): boolean {
    return isScopeCurrent(ticket) && vaultGeneration === ticket.vaultGeneration;
  }

  function issueTicket(kind: ScopeEpochTicketKind = 'scope'): ScopeEpochTicket {
    const capturedScope = activeScope;
    const capturedAuthEpoch = authEpoch;
    const capturedNavEpoch = navEpoch;
    const capturedSceneEpoch = sceneEpoch;
    const capturedVaultGen = vaultGeneration;
    const signal =
      kind === 'scene'
        ? sceneAbort.signal
        : kind === 'nav'
          ? navAbort.signal
          : scopeAbort.signal;

    const ticket: ScopeEpochTicket = {
      kind,
      activeScope: capturedScope,
      authEpoch: capturedAuthEpoch,
      navEpoch: capturedNavEpoch,
      sceneEpoch: capturedSceneEpoch,
      vaultGeneration: capturedVaultGen,
      signal,
      isCurrentScope(): boolean {
        return activeScope === capturedScope && authEpoch === capturedAuthEpoch;
      },
      isCurrentNav(): boolean {
        return (
          activeScope === capturedScope &&
          authEpoch === capturedAuthEpoch &&
          navEpoch === capturedNavEpoch
        );
      },
      isCurrentScene(): boolean {
        return (
          activeScope === capturedScope &&
          authEpoch === capturedAuthEpoch &&
          navEpoch === capturedNavEpoch &&
          sceneEpoch === capturedSceneEpoch
        );
      },
      isCurrentVault(): boolean {
        return (
          activeScope === capturedScope &&
          authEpoch === capturedAuthEpoch &&
          vaultGeneration === capturedVaultGen
        );
      },
      assertCurrentScope(): void {
        if (activeScope !== capturedScope || authEpoch !== capturedAuthEpoch) {
          throw new StaleScopeEpochError(
            capturedScope,
            capturedAuthEpoch,
            activeScope,
            authEpoch
          );
        }
      },
    };

    return ticket;
  }

  function advanceAuthScope(nextScope: VaultScope): ScopeEpochSnapshot {
    const normalized = toUserVaultScope(nextScope);
    const prevScopeAbort = scopeAbort;
    const prevNavAbort = navAbort;
    const prevSceneAbort = sceneAbort;

    activeScope = normalized;
    authEpoch += 1;
    navEpoch += 1;
    sceneEpoch += 1;
    vaultGeneration += 1;

    scopeAbort = new AbortController();
    navAbort = new AbortController();
    sceneAbort = new AbortController();

    safeAbort(prevSceneAbort, 'AUTH_SCOPE_CHANGED');
    safeAbort(prevNavAbort, 'AUTH_SCOPE_CHANGED');
    safeAbort(prevScopeAbort, 'AUTH_SCOPE_CHANGED');

    return getSnapshot();
  }

  function advanceNavigation(): ScopeEpochSnapshot {
    const prevNavAbort = navAbort;
    const prevSceneAbort = sceneAbort;

    navEpoch += 1;
    sceneEpoch += 1;

    navAbort = new AbortController();
    sceneAbort = new AbortController();

    safeAbort(prevSceneAbort, 'NAVIGATION_CHANGED');
    safeAbort(prevNavAbort, 'NAVIGATION_CHANGED');

    return getSnapshot();
  }

  function advanceScene(): ScopeEpochSnapshot {
    const prevSceneAbort = sceneAbort;
    sceneEpoch += 1;
    sceneAbort = new AbortController();
    safeAbort(prevSceneAbort, 'SCENE_CHANGED');
    return getSnapshot();
  }

  function bumpVaultGeneration(): number {
    vaultGeneration += 1;
    return vaultGeneration;
  }

  function registerSessionPurgeHook(fn: SessionPurgeHook): () => void {
    purgeHooks.add(fn);
    return () => {
      purgeHooks.delete(fn);
    };
  }

  function registerCanvasPurgeHook(fn: CanvasPurgeHook): () => void {
    canvasPurgeHooks.add(fn);
    return () => {
      canvasPurgeHooks.delete(fn);
    };
  }

  async function runCanvasPurgeHooks(reason: CanvasPurgeReason = 'manual'): Promise<void> {
    const ctx: CanvasPurgeContext = {
      reason,
      activeScope,
      authEpoch,
      navEpoch,
      sceneEpoch,
    };
    const hooks = Array.from(canvasPurgeHooks);
    await Promise.all(
      hooks.map((hook) =>
        Promise.resolve()
          .then(() => hook(ctx))
          .catch(() => {
            // Fault-isolated: one throwing/rejecting hook must never block remaining canvas purges
          })
      )
    );
  }

  async function runSessionPurgeHooks(
    prevScope: VaultScope,
    nextScope: VaultScope
  ): Promise<void> {
    const normalizedPrev = toUserVaultScope(prevScope);
    const normalizedNext = toUserVaultScope(nextScope);
    const hooks = Array.from(purgeHooks);
    await Promise.all([
      ...hooks.map((hook) =>
        Promise.resolve()
          .then(() => hook(normalizedPrev, normalizedNext))
          .catch(() => {
            // Fault-isolated: one throwing/rejecting hook must never block remaining session purges
          })
      ),
      runCanvasPurgeHooks('auth-scope'),
    ]);
  }

  function getPurgeHookCounts(): { session: number; canvas: number } {
    return {
      session: purgeHooks.size,
      canvas: canvasPurgeHooks.size,
    };
  }

  function resetForTests(nextInitialScope: VaultScope = 'guest'): ScopeEpochSnapshot {
    safeAbort(sceneAbort, 'TEST_RESET');
    safeAbort(navAbort, 'TEST_RESET');
    safeAbort(scopeAbort, 'TEST_RESET');

    activeScope = toUserVaultScope(nextInitialScope);
    authEpoch = 0;
    navEpoch = 0;
    sceneEpoch = 0;
    vaultGeneration = 0;

    scopeAbort = new AbortController();
    navAbort = new AbortController();
    sceneAbort = new AbortController();

    return getSnapshot();
  }

  return {
    getSnapshot,
    issueTicket,
    captureTicket: issueTicket,
    advanceAuthScope,
    transitionScope: advanceAuthScope,
    advanceNavigation,
    advanceScene,
    bumpVaultGeneration,
    isScopeCurrent,
    isNavCurrent,
    isSceneCurrent,
    isVaultCurrent,
    registerSessionPurgeHook,
    runSessionPurgeHooks,
    registerCanvasPurgeHook,
    runCanvasPurgeHooks,
    getPurgeHookCounts,
    resetForTests,
  };
}

export const scopeEpochGuard: ScopeEpochController = createScopeEpochController('guest');
