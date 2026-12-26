import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from 'react';
import {
  ArrowLeft,
  Clapperboard,
  Home,
  LayoutGrid,
  ScanLine,
} from 'lucide-react';
import { useStudioStore, type ActorShareResult } from '../../store/useStudioStore';
import { loadBlobForScope } from '../../platform/db';
import { toUserVaultScope } from '../../types/studio';
import { useT } from '../../i18n/translations';
import { AtelierButton } from '../ui/AtelierButton';
import { AtelierStamp } from '../ui/AtelierStamp';
import { PegbarStrip } from '../ui/PegbarStrip';
import { CharacterSheetTab } from './CharacterSheetTab';
import { LiveActorXRayTab } from './LiveActorXRayTab';
import { SceneDirectorTab } from './SceneDirectorTab';

export type StudioTabId = 'sheet' | 'xray' | 'scene';

export interface ActorStudioViewProps {
  actorId?: string | null;
  missingActorId?: string | null;
  initialTab?: StudioTabId;
  initialXRayOn?: boolean;
  initialPreviewUrl?: string | null;
}

const TAB_ORDER: readonly StudioTabId[] = ['sheet', 'xray', 'scene'];

/**
 * Surface 3 — Single Clean 3-Tab Actor Studio (`/studio/:id`).
 * Tabs:
 *   1. Character Sheet (`Gate-0` & `Gate-1` empty slot + untouched original drawing + Share)
 *   2. Live Actor & X-Ray (`Gate-2` empty slot + single X-Ray toggle)
 *   3. Scene & Director (`Gate-3 · %0 AI` persistent scene draft + honest export gating)
 */
export default function ActorStudioView({
  actorId,
  missingActorId = null,
  initialTab = 'sheet',
  initialXRayOn = false,
  initialPreviewUrl = null,
}: ActorStudioViewProps) {
  const {
    actors,
    activeActorId,
    cloudUser,
    engineCapabilities,
    engineHealth,
    setSurface,
  } = useStudioStore();
  const t = useT();

  const resolvedActorId = actorId !== undefined ? actorId : activeActorId;
  const actor =
    missingActorId || !resolvedActorId
      ? null
      : actors.find((a) => a.id === resolvedActorId) ?? null;

  const scope = toUserVaultScope(cloudUser?.id ?? 'guest');
  const [activeTab, setActiveTab] = useState<StudioTabId>(initialTab);
  const [xrayOn, setXRayOn] = useState(initialXRayOn);
  const [previewUrl, setPreviewUrl] = useState<string | null>(initialPreviewUrl);
  const [previewMissing, setPreviewMissing] = useState(false);
  const [shareState, setShareState] = useState<{
    actorId: string;
    result: ActorShareResult;
  } | null>(null);
  const tabRefs = useRef<Partial<Record<StudioTabId, HTMLButtonElement | null>>>({});

  const shareResult =
    actor && shareState && shareState.actorId === actor.id ? shareState.result : null;

  const handleShareResult = useCallback(
    (res: ActorShareResult | null) => {
      if (!actor || !res) {
        setShareState(null);
        return;
      }
      setShareState({ actorId: actor.id, result: res });
    },
    [actor]
  );

  const handlePreviewError = useCallback(() => {
    setPreviewUrl(null);
    setPreviewMissing(true);
  }, []);

  useEffect(() => {
    setShareState(null);
  }, [actor?.id]);

  useEffect(() => {
    if (initialPreviewUrl !== null) {
      setPreviewUrl(initialPreviewUrl);
      setPreviewMissing(false);
      return undefined;
    }

    let active = true;
    let objectUrl: string | null = null;

    setPreviewUrl(null);
    if (!actor?.sourceBlobKey) {
      setPreviewMissing(true);
      return undefined;
    }

    setPreviewMissing(false);
    void loadBlobForScope(scope, actor.sourceBlobKey)
      .then((blob) => {
        if (!active) return;
        if (!blob || blob.size <= 0) {
          setPreviewUrl(null);
          setPreviewMissing(true);
          return;
        }
        objectUrl = URL.createObjectURL(blob);
        setPreviewUrl(objectUrl);
      })
      .catch(() => {
        if (!active) return;
        setPreviewUrl(null);
        setPreviewMissing(true);
      });

    return () => {
      active = false;
      if (objectUrl) {
        try {
          URL.revokeObjectURL(objectUrl);
        } catch {
          // ignore
        }
      }
    };
  }, [actor?.sourceBlobKey, initialPreviewUrl, scope]);

  if (!actor) {
    return (
      <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col items-center justify-center px-5 py-12 text-center">
        <div className="atelier-card w-full space-y-5 rounded-3xl px-6 py-10 sm:px-10">
          <PegbarStrip />
          <h1 className="text-xl font-extrabold tracking-tight text-ink-primary sm:text-2xl">
            {t('studioMissingTitle')}
          </h1>
          <p className="mx-auto max-w-md text-sm leading-relaxed text-ink-muted">
            {t('studioMissingDesc')}
          </p>
          <div className="flex flex-wrap items-center justify-center gap-2.5 pt-2">
            <AtelierButton variant="primary" size="md" onClick={() => setSurface('cast')}>
              <ArrowLeft className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{t('studioBackToCastBtn')}</span>
            </AtelierButton>
            <AtelierButton variant="secondary" size="md" onClick={() => setSurface('showcase')}>
              <Home className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{t('studioBackToHomeBtn')}</span>
            </AtelierButton>
          </div>
        </div>
      </main>
    );
  }

  const engineState = engineHealth?.connectionState ?? engineCapabilities.connectionState;
  const engineStampLabel =
    engineState === 'ready'
      ? t('showcaseEngineReadyBadge')
      : engineState === 'degraded'
        ? t('showcaseEngineDegradedBadge')
        : t('shellStatusBadge');
  const engineStampTone =
    engineState === 'ready' ? 'ok' : engineState === 'degraded' ? 'warn' : 'sketch';

  const tabs = [
    { id: 'sheet' as const, label: t('studioTabSheet'), Icon: LayoutGrid },
    { id: 'xray' as const, label: t('studioTabXRay'), Icon: ScanLine },
    { id: 'scene' as const, label: t('studioTabScene'), Icon: Clapperboard },
  ];

  const handleTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>, currentId: StudioTabId) => {
    const idx = TAB_ORDER.indexOf(currentId);
    let nextId: StudioTabId | null = null;
    if (e.key === 'ArrowRight') {
      nextId = TAB_ORDER[(idx + 1) % TAB_ORDER.length];
    } else if (e.key === 'ArrowLeft') {
      nextId = TAB_ORDER[(idx - 1 + TAB_ORDER.length) % TAB_ORDER.length];
    } else if (e.key === 'Home') {
      nextId = TAB_ORDER[0];
    } else if (e.key === 'End') {
      nextId = TAB_ORDER[TAB_ORDER.length - 1];
    }
    if (!nextId) return;
    e.preventDefault();
    setActiveTab(nextId);
    tabRefs.current[nextId]?.focus();
  };

  const handleOpenShare = (shareId: string) => {
    setSurface('share', shareId);
  };

  return (
    <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
      {/* Studio Header Bar */}
      <section className="atelier-card space-y-5 rounded-3xl p-4 sm:p-6">
        <PegbarStrip />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex min-w-0 flex-wrap items-center gap-3">
            <AtelierButton
              variant="secondary"
              size="sm"
              onClick={() => setSurface('cast')}
            >
              <ArrowLeft className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{t('studioBackToCastBtn')}</span>
            </AtelierButton>

            <h1 className="min-w-0 truncate text-xl font-extrabold tracking-tight text-ink-primary sm:text-2xl">
              {actor.name}
            </h1>
          </div>

          <AtelierStamp tone={engineStampTone}>{engineStampLabel}</AtelierStamp>
        </div>

        {/* 3 Clean Studio Tabs */}
        <div
          role="tablist"
          aria-label={t('studioTabsAria')}
          className="grid grid-cols-1 gap-2 rounded-2xl border border-line bg-subtle p-1.5 sm:grid-cols-3"
        >
          {tabs.map(({ id, label, Icon }) => {
            const selected = activeTab === id;
            return (
              <button
                key={id}
                ref={(el) => {
                  tabRefs.current[id] = el;
                }}
                id={`studio-tab-${id}`}
                type="button"
                role="tab"
                aria-selected={selected}
                aria-controls={`studio-panel-${id}`}
                tabIndex={selected ? 0 : -1}
                onClick={() => setActiveTab(id)}
                onKeyDown={(e) => handleTabKeyDown(e, id)}
                className={`inline-flex min-h-[44px] items-center justify-center gap-2 rounded-xl border px-3 py-2 text-xs font-bold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-sketch focus-visible:ring-offset-2 focus-visible:ring-offset-subtle sm:text-sm ${
                  selected
                    ? 'border-line bg-paper text-ink-primary shadow-sm'
                    : 'border-transparent bg-transparent text-ink-muted hover:text-ink-primary'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* Active Tab Panel */}
      <div
        id={`studio-panel-${activeTab}`}
        role="tabpanel"
        aria-labelledby={`studio-tab-${activeTab}`}
        className="w-full"
      >
        {activeTab === 'sheet' && (
          <CharacterSheetTab
            key={actor.id}
            actor={actor}
            previewUrl={previewUrl}
            previewMissing={previewMissing}
            shareResult={shareResult}
            onShareResult={handleShareResult}
            onOpenShare={handleOpenShare}
            onPreviewError={handlePreviewError}
          />
        )}

        {activeTab === 'xray' && (
          <LiveActorXRayTab
            key={actor.id}
            actor={actor}
            previewUrl={previewUrl}
            previewMissing={previewMissing}
            xrayOn={xrayOn}
            onToggleXRay={setXRayOn}
            onPreviewError={handlePreviewError}
          />
        )}

        {activeTab === 'scene' && (
          <SceneDirectorTab
            key={actor.id}
            actor={actor}
            previewUrl={previewUrl}
            previewMissing={previewMissing}
            shareResult={shareResult}
            onShareResult={handleShareResult}
            onOpenShare={handleOpenShare}
            onPreviewError={handlePreviewError}
          />
        )}
      </div>
    </main>
  );
}
