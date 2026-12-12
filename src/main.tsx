import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
// Self-hosted Latin + Turkish (latin-ext) fonts only — 0 external CDN calls, 100% GDPR/KVKK & offline PWA!
import '@fontsource/plus-jakarta-sans/latin-400.css';
import '@fontsource/plus-jakarta-sans/latin-500.css';
import '@fontsource/plus-jakarta-sans/latin-600.css';
import '@fontsource/plus-jakarta-sans/latin-700.css';
import '@fontsource/plus-jakarta-sans/latin-800.css';
import '@fontsource/plus-jakarta-sans/latin-ext-400.css';
import '@fontsource/plus-jakarta-sans/latin-ext-500.css';
import '@fontsource/plus-jakarta-sans/latin-ext-600.css';
import '@fontsource/plus-jakarta-sans/latin-ext-700.css';
import '@fontsource/plus-jakarta-sans/latin-ext-800.css';
import '@fontsource/jetbrains-mono/latin-500.css';
import '@fontsource/jetbrains-mono/latin-600.css';
import '@fontsource/jetbrains-mono/latin-700.css';
import '@fontsource/jetbrains-mono/latin-ext-500.css';
import '@fontsource/jetbrains-mono/latin-ext-600.css';
import '@fontsource/jetbrains-mono/latin-ext-700.css';
import './index.css';
import App from './App';
import { StudioErrorBoundary } from './components/ui/StudioErrorBoundary';

interface SwLifecycleWindow extends Window {
  __inktropeSwUpdateReady?: boolean;
  __inktropeApplySwUpdate?: () => Promise<void>;
  __inktropeSwReloaded?: boolean;
}

function setupSafeServiceWorkerLifecycle(): void {
  if (!import.meta.env.PROD || typeof window === 'undefined' || typeof navigator === 'undefined') {
    return;
  }

  let swContainer: ServiceWorkerContainer | undefined;
  try {
    if (!('serviceWorker' in navigator)) return;
    swContainer = navigator.serviceWorker;
  } catch {
    // Restricted sandboxed iframe or private browsing mode threw SecurityError on getter access
    return;
  }
  if (!swContainer || typeof swContainer.register !== 'function') return;

  let hadInitialController = false;
  try {
    hadInitialController = Boolean(swContainer.controller);
  } catch {
    hadInitialController = false;
  }

  let activeRegistration: ServiceWorkerRegistration | null = null;
  let warmupScheduled = false;

  const postWarmStudioAssets = (reg?: ServiceWorkerRegistration | null) => {
    try {
      if (navigator.onLine === false) return;
      const target = reg?.active ?? swContainer?.controller ?? null;
      target?.postMessage({ type: 'WARM_STUDIO_ASSETS' });
    } catch {
      // Ignore postMessage / SecurityError failures
    }
  };

  const scheduleIdleAssetWarmup = (reg?: ServiceWorkerRegistration | null) => {
    try {
      if (warmupScheduled || navigator.onLine === false) return;
      warmupScheduled = true;
      const run = () => {
        warmupScheduled = false;
        postWarmStudioAssets(reg ?? activeRegistration);
      };
      if ('requestIdleCallback' in window && typeof window.requestIdleCallback === 'function') {
        window.requestIdleCallback(run, { timeout: 3_500 });
      } else {
        window.setTimeout(run, 1_500);
      }
    } catch {
      warmupScheduled = false;
    }
  };

  let swReloadInFlight = false;
  const triggerReloadOnce = () => {
    const win = window as SwLifecycleWindow;
    if (swReloadInFlight || win.__inktropeSwReloaded) return;
    swReloadInFlight = true;
    win.__inktropeSwReloaded = true;
    try {
      window.location.reload();
    } catch {
      // ignore restricted reload environments
    }
  };

  const announceGentleSwUpdate = (reg: ServiceWorkerRegistration) => {
    const win = window as SwLifecycleWindow;
    win.__inktropeSwUpdateReady = true;
    win.__inktropeApplySwUpdate = async () => {
      try {
        const waiting = reg.waiting;
        if (!waiting) {
          return;
        }
        try {
          swContainer?.addEventListener('controllerchange', triggerReloadOnce, { once: true });
        } catch {
          // ignore
        }
        waiting.postMessage({ type: 'SKIP_WAITING' });
      } catch {
        // ignore postMessage errors and resolve cleanly
      }
    };
    try {
      window.dispatchEvent(
        new CustomEvent('inktrope:sw-update-ready', { detail: { registration: reg } })
      );
    } catch {
      // ignore CustomEvent error
    }
  };

  const registerSafely = async () => {
    try {
      const reg = await swContainer!.register('/sw.js');
      activeRegistration = reg;

      if (reg.active) {
        scheduleIdleAssetWarmup(reg);
      }

      if (hadInitialController && reg.waiting) {
        announceGentleSwUpdate(reg);
      }

      reg.addEventListener('updatefound', () => {
        const installing = reg.installing;
        if (!installing) return;
        installing.addEventListener('statechange', () => {
          if (installing.state === 'activated') {
            scheduleIdleAssetWarmup(reg);
            if (hadInitialController) {
              announceGentleSwUpdate(reg);
            }
          } else if (installing.state === 'installed' && hadInitialController) {
            announceGentleSwUpdate(reg);
          }
        });
      });
    } catch {
      // Offline PWA / private browsing / restricted iframe SW registration failed gracefully
    }
  };

  if (document.readyState === 'complete') {
    void registerSafely();
  } else {
    window.addEventListener(
      'load',
      () => {
        void registerSafely();
      },
      { once: true }
    );
  }

  window.addEventListener('online', () => {
    scheduleIdleAssetWarmup(activeRegistration);
  });
}

setupSafeServiceWorkerLifecycle();

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <StudioErrorBoundary>
      <App />
    </StudioErrorBoundary>
  </StrictMode>
);
