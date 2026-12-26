/**
 * INKTROPE F2-06 — Hardware Camera/Microphone Permission & Lifecycle Shield (`mediaCaptureGuard.ts`)
 * --------------------------------------------------------------------------------------------------
 * Rank-2 (`audio-mocap-core`) hardware media lease manager (`Tarjan SCC = 0`, zero store/UI imports).
 *
 * Guarantees (`U5-16..19`, `VETO-S2-06`, `CS-0`):
 *  1. Late-Resolution Leak Shield: If the user switches studios (`scopeEpochGuard` `navEpoch`),
 *     logs out/switches accounts (`scopeSignal`), or unmounts (`opts.signal`) while the browser's
 *     permission prompt is still open, every `MediaStreamTrack` resolved moments later is `.stop()`ped
 *     at the exact microtask of resolution so camera/mic hardware LEDs NEVER remain lit.
 *  2. Hardware Timeout Guard: Enforces a default `8_000 ms` acquisition deadline (stopping any stream
 *     that resolves after timeout).
 *  3. Hot-Unplug Detection: Subscribes to `ended` on every active track and fires `onHardwareTrackEnded`
 *     only on genuine external hardware disconnects/revocations (never on intentional `lease.release()`).
 *  4. Session Purge Integration: Registers with `scopeEpochGuard.registerSessionPurgeHook` so account
 *     transitions immediately release all open `ManagedMediaLease` instances.
 */

import { StaleScopeEpochError, scopeEpochGuard } from './scopeEpochGuard';
import type { TranslationKey } from '../i18n/translations';

export type MediaFailureKind =
  | 'permission-denied'
  | 'device-not-found'
  | 'device-busy'
  | 'timeout'
  | 'disconnected'
  | 'aborted'
  | 'unsupported'
  | 'unknown';

export interface ManagedMediaLease {
  readonly stream: MediaStream;
  release(): void;
  readonly isReleased: boolean;
}

export interface AcquireManagedUserMediaOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
  bindNavEpoch?: boolean;
  onHardwareTrackEnded?: (track: MediaStreamTrack) => void;
}

const DEFAULT_MEDIA_TIMEOUT_MS = 8_000;

const AUDIO_RECORDER_MIME_CANDIDATES = [
  'audio/webm;codecs=opus',
  'audio/webm',
  'audio/mp4;codecs=mp4a.40.2',
  'audio/mp4',
  'audio/ogg;codecs=opus',
  'audio/ogg',
] as const;

const VIDEO_RECORDER_MIME_CANDIDATES = [
  'video/mp4;codecs=avc1.42001f,mp4a.40.2',
  'video/mp4;codecs=avc1.420028,mp4a.40.2',
  'video/mp4;codecs=avc1.42E01E,mp4a.40.2',
  'video/mp4',
  'video/webm;codecs=vp9,opus',
  'video/webm;codecs=vp8,opus',
  'video/webm',
] as const;

export class MediaCaptureError extends Error {
  readonly kind: MediaFailureKind;
  readonly causeError?: unknown;

  constructor(kind: MediaFailureKind, message: string, causeError?: unknown) {
    super(message);
    this.kind = kind;
    this.causeError = causeError;
    if (kind === 'aborted') {
      this.name = 'AbortError';
    } else if (kind === 'timeout') {
      this.name = 'TimeoutError';
    } else if (kind === 'unsupported') {
      this.name = 'NotSupportedError';
    } else if (kind === 'permission-denied') {
      this.name = 'NotAllowedError';
    } else if (kind === 'device-not-found') {
      this.name = 'NotFoundError';
    } else if (kind === 'device-busy') {
      this.name = 'NotReadableError';
    } else {
      this.name = 'MediaCaptureError';
    }
    Object.setPrototypeOf(this, MediaCaptureError.prototype);
  }
}

const _activeLeases = new Set<ManagedMediaLease>();
let _sessionPurgeRegistered = false;

function ensureSessionPurgeRegistered(): void {
  if (_sessionPurgeRegistered) return;
  _sessionPurgeRegistered = true;
  scopeEpochGuard.registerSessionPurgeHook(() => {
    purgeAllManagedMediaLeases();
  });
}

/**
 * Releases every active `ManagedMediaLease` immediately (invoked automatically on session purge).
 */
export function purgeAllManagedMediaLeases(): number {
  const snapshot = Array.from(_activeLeases);
  _activeLeases.clear();
  for (const lease of snapshot) {
    try {
      lease.release();
    } catch {
      // Isolate cleanup errors across leases
    }
  }
  return snapshot.length;
}

export function getActiveManagedMediaLeaseCount(): number {
  return _activeLeases.size;
}

/**
 * Null-safe track stopper that halts every `MediaStreamTrack` on `stream` without throwing.
 */
export function stopMediaStreamSafely(stream: MediaStream | null | undefined): void {
  if (!stream || typeof stream.getTracks !== 'function') return;
  let tracks: MediaStreamTrack[] = [];
  try {
    tracks = stream.getTracks();
  } catch {
    return;
  }
  for (const track of tracks) {
    try {
      track.stop();
    } catch {
      // Ignore already-stopped or detached track exceptions
    }
  }
}

/**
 * Classifies browser `DOMException` / `MediaCaptureError` / timeout / abort failures into canonical `MediaFailureKind`.
 */
export function classifyMediaCaptureError(err: unknown): MediaFailureKind {
  if (err instanceof MediaCaptureError) {
    return err.kind;
  }
  if (err instanceof StaleScopeEpochError) {
    return 'aborted';
  }

  let name = '';
  let message = '';
  if (err && typeof err === 'object') {
    const rec = err as { name?: unknown; message?: unknown; code?: unknown };
    if (typeof rec.name === 'string') name = rec.name;
    if (typeof rec.message === 'string') message = rec.message;
    if (rec.code === 'STALE_SCOPE_EPOCH') return 'aborted';
  } else if (typeof err === 'string') {
    message = err;
  }

  const lowerName = name.toLowerCase();
  const lowerMsg = message.toLowerCase();

  if (
    lowerName === 'aborterror' ||
    /\babort(ed)?\b|\bcancel(led|ed)?\b|stale[_\s-]?scope/.test(lowerMsg)
  ) {
    return 'aborted';
  }

  if (lowerName === 'timeouterror' || /\btimed?\s*out\b|\btimeout\b/.test(lowerMsg)) {
    return 'timeout';
  }

  if (
    lowerName === 'notallowederror' ||
    lowerName === 'permissiondeniederror' ||
    lowerName === 'securityerror' ||
    /permission\s*denied|not\s*allowed|denied\s*by\s*system/.test(lowerMsg)
  ) {
    return 'permission-denied';
  }

  if (
    lowerName === 'notfounderror' ||
    lowerName === 'devicesnotfounderror' ||
    lowerName === 'overconstrainederror' ||
    lowerName === 'constraintnotsatisfiederror' ||
    /device.*not\s*found|requested\s*device\s*not\s*found|no\s*(audio|video|media)\s*input/.test(
      lowerMsg
    )
  ) {
    return 'device-not-found';
  }

  if (
    lowerName === 'notreadableerror' ||
    lowerName === 'trackstarterror' ||
    lowerName === 'sourceunavailableerror' ||
    /could\s*not\s*start\s*(audio|video|media)|device\s*in\s*use|hardware\s*error|not\s*readable/.test(
      lowerMsg
    )
  ) {
    return 'device-busy';
  }

  if (
    lowerName === 'notsupportederror' ||
    (lowerName === 'typeerror' &&
      /mediadevices|getusermedia|unsupported|secure\s*context|https/.test(lowerMsg)) ||
    /getusermedia.*not\s*supported|mediadevices.*unavailable/.test(lowerMsg)
  ) {
    return 'unsupported';
  }

  if (/disconnected|unplugged|track.*ended/.test(lowerMsg)) {
    return 'disconnected';
  }

  return 'unknown';
}

/**
 * Maps `MediaFailureKind` to CS-0 pre-locked `TranslationKey` entries (`micErr*` / `camErr*`).
 */
export function mediaFailureToTranslationKey(
  kind: MediaFailureKind,
  device: 'mic' | 'camera'
): TranslationKey {
  if (device === 'mic') {
    switch (kind) {
      case 'permission-denied':
        return 'micErrPermissionDenied';
      case 'device-not-found':
      case 'unsupported':
      case 'disconnected':
        return 'micErrNotFound';
      case 'device-busy':
      case 'timeout':
      case 'aborted':
      case 'unknown':
      default:
        return 'micErrBusy';
    }
  }

  switch (kind) {
    case 'permission-denied':
      return 'camErrPermissionDenied';
    case 'device-not-found':
    case 'unsupported':
    case 'disconnected':
      return 'camErrNotFound';
    case 'device-busy':
    case 'timeout':
    case 'aborted':
    case 'unknown':
    default:
      return 'camErrBusy';
  }
}

/**
 * Cross-browser safe `MediaRecorder` MIME selector (Chrome, Firefox, iOS/macOS Safari).
 * Returns the first supported canonical MIME string, or `''` when `MediaRecorder` / `isTypeSupported`
 * is unavailable or none of the candidates report support.
 */
export function pickSupportedMediaRecorderMime(kind: 'audio' | 'video'): string {
  if (
    typeof MediaRecorder === 'undefined' ||
    typeof MediaRecorder.isTypeSupported !== 'function'
  ) {
    return '';
  }

  const candidates =
    kind === 'audio' ? AUDIO_RECORDER_MIME_CANDIDATES : VIDEO_RECORDER_MIME_CANDIDATES;

  for (const mime of candidates) {
    try {
      if (MediaRecorder.isTypeSupported(mime)) {
        return mime;
      }
    } catch {
      // Ignore browsers that throw on unfamiliar codec strings
    }
  }
  return '';
}

/**
 * Acquires a hardware camera/microphone stream wrapped in a leak-proof `ManagedMediaLease`.
 */
export async function acquireManagedUserMedia(
  constraints: MediaStreamConstraints,
  opts?: AcquireManagedUserMediaOptions
): Promise<ManagedMediaLease> {
  ensureSessionPurgeRegistered();

  if (
    typeof navigator === 'undefined' ||
    !navigator.mediaDevices ||
    typeof navigator.mediaDevices.getUserMedia !== 'function'
  ) {
    throw new MediaCaptureError(
      'unsupported',
      'navigator.mediaDevices.getUserMedia is not available in this environment.'
    );
  }

  const bindNav = opts?.bindNavEpoch !== false;
  const ticket = scopeEpochGuard.captureTicket(bindNav ? 'nav' : 'scope');
  const snap = scopeEpochGuard.getSnapshot();
  const callerSignal = opts?.signal;
  const timeoutMs =
    typeof opts?.timeoutMs === 'number' && Number.isFinite(opts.timeoutMs) && opts.timeoutMs > 0
      ? Math.floor(opts.timeoutMs)
      : DEFAULT_MEDIA_TIMEOUT_MS;

  const isInvalidated = (): boolean => {
    if (callerSignal?.aborted) return true;
    if (snap.scopeSignal.aborted) return true;
    if (!ticket.isCurrentScope()) return true;
    if (bindNav && (snap.navSignal.aborted || !ticket.isCurrentNav())) return true;
    return false;
  };

  if (isInvalidated()) {
    throw new MediaCaptureError('aborted', 'Media capture aborted before hardware request.');
  }

  let settled = false;
  let timedOut = false;
  let abortedWhilePending = false;
  let stoppedLateStream = false;
  let timeoutId: ReturnType<typeof setTimeout> | null = null;
  const pendingCleanups: Array<() => void> = [];

  const stopStreamOnce = (targetStream: MediaStream | null | undefined): void => {
    if (stoppedLateStream) return;
    stoppedLateStream = true;
    stopMediaStreamSafely(targetStream);
  };

  const cleanupPendingWatchers = (): void => {
    if (timeoutId !== null) {
      clearTimeout(timeoutId);
      timeoutId = null;
    }
    while (pendingCleanups.length > 0) {
      const fn = pendingCleanups.pop();
      try {
        fn?.();
      } catch {
        // Ignore listener removal errors
      }
    }
  };

  const rawGetUserMediaPromise = navigator.mediaDevices.getUserMedia(constraints);

  let stream: MediaStream;
  try {
    stream = await new Promise<MediaStream>((resolve, reject) => {
      const onAbortSignal = (): void => {
        if (settled) return;
        settled = true;
        abortedWhilePending = true;
        cleanupPendingWatchers();
        reject(
          new MediaCaptureError(
            'aborted',
            'Media capture cancelled while awaiting hardware permission.'
          )
        );
      };

      const watchSignal = (sig: AbortSignal | undefined): void => {
        if (!sig) return;
        if (sig.aborted) {
          onAbortSignal();
          return;
        }
        sig.addEventListener('abort', onAbortSignal, { once: true });
        pendingCleanups.push(() => sig.removeEventListener('abort', onAbortSignal));
      };

      watchSignal(callerSignal);
      watchSignal(snap.scopeSignal);
      if (bindNav) {
        watchSignal(snap.navSignal);
      }

      if (!settled) {
        timeoutId = setTimeout(() => {
          if (settled) return;
          settled = true;
          timedOut = true;
          cleanupPendingWatchers();
          reject(
            new MediaCaptureError(
              'timeout',
              `Media capture timed out after ${timeoutMs}ms waiting for hardware/permission.`
            )
          );
        }, timeoutMs);
        (timeoutId as unknown as { unref?: () => void })?.unref?.();
      }

      rawGetUserMediaPromise.then(
        (acquiredStream) => {
          // CRITICAL LATE-RESOLUTION SHIELD: if cancelled, navigated, or timed out while
          // the permission dialog was open, stop every track immediately so LEDs turn off!
          if (settled || timedOut || abortedWhilePending || isInvalidated()) {
            stopStreamOnce(acquiredStream);
            if (!settled) {
              settled = true;
              cleanupPendingWatchers();
              reject(
                new MediaCaptureError(
                  'aborted',
                  'Media capture invalidated upon stream resolution; hardware tracks stopped.'
                )
              );
            }
            return;
          }
          settled = true;
          cleanupPendingWatchers();
          resolve(acquiredStream);
        },
        (err) => {
          if (settled) return;
          settled = true;
          cleanupPendingWatchers();
          reject(err);
        }
      );
    });
  } catch (err) {
    rawGetUserMediaPromise
      .then((lateStream) => {
        stopStreamOnce(lateStream);
      })
      .catch(() => {});
    throw err;
  }

  // Double-verify epoch/abort state right after microtask boundary
  if (isInvalidated()) {
    stopStreamOnce(stream);
    throw new MediaCaptureError('aborted', 'Media capture aborted immediately after acquisition.');
  }

  let released = false;
  const activeListenerCleanups: Array<() => void> = [];

  const release = (): void => {
    if (released) return;
    released = true;
    _activeLeases.delete(lease);
    while (activeListenerCleanups.length > 0) {
      const fn = activeListenerCleanups.pop();
      try {
        fn?.();
      } catch {
        // Ignore listener teardown errors
      }
    }
    stopMediaStreamSafely(stream);
  };

  const lease: ManagedMediaLease = {
    get stream(): MediaStream {
      return stream;
    },
    release,
    get isReleased(): boolean {
      return released;
    },
  };

  // Bind active lease auto-release on caller signal, scope signal, and optional nav signal
  const bindAutoReleaseSignal = (sig: AbortSignal | undefined): void => {
    if (!sig) return;
    if (sig.aborted) {
      release();
      return;
    }
    const onAbort = (): void => {
      release();
    };
    sig.addEventListener('abort', onAbort, { once: true });
    activeListenerCleanups.push(() => sig.removeEventListener('abort', onAbort));
  };

  bindAutoReleaseSignal(callerSignal);
  bindAutoReleaseSignal(snap.scopeSignal);
  if (bindNav) {
    bindAutoReleaseSignal(snap.navSignal);
  }

  if (released) {
    throw new MediaCaptureError('aborted', 'Media capture aborted during lease binding.');
  }

  // Subscribe to hardware `ended` events on every track (USB unplug / OS camera revoke)
  let tracks: MediaStreamTrack[] = [];
  try {
    tracks = typeof stream.getTracks === 'function' ? stream.getTracks() : [];
  } catch {
    tracks = [];
  }

  for (const track of tracks) {
    if (!track || typeof track.addEventListener !== 'function') continue;
    const onEnded = (): void => {
      if (released) return;
      // Release lease first so remaining sibling tracks are also stopped cleanly
      release();
      try {
        opts?.onHardwareTrackEnded?.(track);
      } catch {
        // Isolate consumer callback exceptions
      }
    };
    track.addEventListener('ended', onEnded, { once: true });
    activeListenerCleanups.push(() => {
      try {
        track.removeEventListener('ended', onEnded);
      } catch {
        // Ignore
      }
    });

    // Handle race where hardware unplugged synchronously before listener registration
    if (track.readyState === 'ended') {
      release();
      try {
        opts?.onHardwareTrackEnded?.(track);
      } catch {
        // Ignore
      }
      throw new MediaCaptureError(
        'disconnected',
        'Media hardware track ended immediately upon acquisition.'
      );
    }
  }

  _activeLeases.add(lease);
  return lease;
}
