import { toUserVaultScope, type VaultScope } from '../types/studio';

export { toUserVaultScope, type VaultScope };

export type ScopeEpochTicketKind = 'scope' | 'nav';

export type SessionPurgeHook = (
  prevScope: VaultScope,
  nextScope: VaultScope
) => void | Promise<void>;

export interface ScopeEpochSnapshot {
  readonly activeScope: VaultScope;
  readonly authEpoch: number;
  readonly navEpoch: number;
  readonly vaultGeneration: number;
  readonly scopeAbort: AbortController;
  readonly navAbort: AbortController;
  readonly scopeSignal: AbortSignal;
  readonly navSignal: AbortSignal;
}

export interface ScopeEpochTicket {
  readonly kind: ScopeEpochTicketKind;
  readonly activeScope: VaultScope;
  readonly authEpoch: number;
  readonly navEpoch: number;
  readonly vaultGeneration: number;
  readonly signal: AbortSignal;
  isCurrentScope(): boolean;
  isCurrentNav(): boolean;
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
  captureTicket(kind?: ScopeEpochTicketKind): ScopeEpochTicket;
  advanceAuthScope(nextScope: VaultScope): ScopeEpochSnapshot;
  transitionScope(nextScope: VaultScope): ScopeEpochSnapshot;
  advanceNavigation(): ScopeEpochSnapshot;
  bumpVaultGeneration(): number;
  isScopeCurrent(ticket: Pick<ScopeEpochTicket, 'activeScope' | 'authEpoch'>): boolean;
  isNavCurrent(ticket: Pick<ScopeEpochTicket, 'activeScope' | 'authEpoch' | 'navEpoch'>): boolean;
  isVaultCurrent(
    ticket: Pick<ScopeEpochTicket, 'activeScope' | 'authEpoch' | 'vaultGeneration'>
  ): boolean;
  registerSessionPurgeHook(fn: SessionPurgeHook): () => void;
  runSessionPurgeHooks(prevScope: VaultScope, nextScope: VaultScope): Promise<void>;
  getPurgeHookCount(): number;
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
 * Isolated 3-axis scope & epoch controller (`activeScope`, `authEpoch`, `navEpoch`, `vaultGeneration`)
 * with hierarchical `AbortController` cancellation and fault-isolated session purge hooks.
 */
export function createScopeEpochController(
  initialScope: VaultScope = 'guest'
): ScopeEpochController {
  let activeScope: VaultScope = toUserVaultScope(initialScope);
  let authEpoch = 0;
  let navEpoch = 0;
  let vaultGeneration = 0;

  let scopeAbort = new AbortController();
  let navAbort = new AbortController();

  const purgeHooks = new Set<SessionPurgeHook>();

  function getSnapshot(): ScopeEpochSnapshot {
    return {
      activeScope,
      authEpoch,
      navEpoch,
      vaultGeneration,
      scopeAbort,
      navAbort,
      scopeSignal: scopeAbort.signal,
      navSignal: navAbort.signal,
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

  function isVaultCurrent(
    ticket: Pick<ScopeEpochTicket, 'activeScope' | 'authEpoch' | 'vaultGeneration'>
  ): boolean {
    return isScopeCurrent(ticket) && vaultGeneration === ticket.vaultGeneration;
  }

  function issueTicket(kind: ScopeEpochTicketKind = 'scope'): ScopeEpochTicket {
    const capturedScope = activeScope;
    const capturedAuthEpoch = authEpoch;
    const capturedNavEpoch = navEpoch;
    const capturedVaultGen = vaultGeneration;
    const signal = kind === 'nav' ? navAbort.signal : scopeAbort.signal;

    return {
      kind,
      activeScope: capturedScope,
      authEpoch: capturedAuthEpoch,
      navEpoch: capturedNavEpoch,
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
  }

  function advanceAuthScope(nextScope: VaultScope): ScopeEpochSnapshot {
    const normalized = toUserVaultScope(nextScope);
    const prevScopeAbort = scopeAbort;
    const prevNavAbort = navAbort;

    activeScope = normalized;
    authEpoch += 1;
    navEpoch += 1;
    vaultGeneration += 1;

    scopeAbort = new AbortController();
    navAbort = new AbortController();

    safeAbort(prevNavAbort, 'AUTH_SCOPE_CHANGED');
    safeAbort(prevScopeAbort, 'AUTH_SCOPE_CHANGED');

    return getSnapshot();
  }

  function advanceNavigation(): ScopeEpochSnapshot {
    const prevNavAbort = navAbort;
    navEpoch += 1;
    navAbort = new AbortController();
    safeAbort(prevNavAbort, 'NAVIGATION_CHANGED');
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

  async function runSessionPurgeHooks(
    prevScope: VaultScope,
    nextScope: VaultScope
  ): Promise<void> {
    const normalizedPrev = toUserVaultScope(prevScope);
    const normalizedNext = toUserVaultScope(nextScope);
    const hooks = Array.from(purgeHooks);
    await Promise.all(
      hooks.map((hook) =>
        Promise.resolve()
          .then(() => hook(normalizedPrev, normalizedNext))
          .catch(() => {
            // Fault-isolated: one throwing hook never blocks remaining session purges
          })
      )
    );
  }

  function getPurgeHookCount(): number {
    return purgeHooks.size;
  }

  function resetForTests(nextInitialScope: VaultScope = 'guest'): ScopeEpochSnapshot {
    safeAbort(navAbort, 'TEST_RESET');
    safeAbort(scopeAbort, 'TEST_RESET');

    activeScope = toUserVaultScope(nextInitialScope);
    authEpoch = 0;
    navEpoch = 0;
    vaultGeneration = 0;

    scopeAbort = new AbortController();
    navAbort = new AbortController();

    return getSnapshot();
  }

  return {
    getSnapshot,
    issueTicket,
    captureTicket: issueTicket,
    advanceAuthScope,
    transitionScope: advanceAuthScope,
    advanceNavigation,
    bumpVaultGeneration,
    isScopeCurrent,
    isNavCurrent,
    isVaultCurrent,
    registerSessionPurgeHook,
    runSessionPurgeHooks,
    getPurgeHookCount,
    resetForTests,
  };
}

export const scopeEpochGuard: ScopeEpochController = createScopeEpochController('guest');
