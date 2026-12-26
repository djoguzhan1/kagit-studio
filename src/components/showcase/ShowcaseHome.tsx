import { useEffect } from 'react';
import {
  ArrowRight,
  Check,
  LayoutGrid,
  PenTool,
  Play,
  ScanLine,
  ShieldCheck,
  Users,
} from 'lucide-react';
import { useStudioStore } from '../../store/useStudioStore';
import { useT, useTFmt } from '../../i18n/translations';
import { AtelierButton } from '../ui/AtelierButton';
import { AtelierStamp } from '../ui/AtelierStamp';
import { PegbarStrip } from '../ui/PegbarStrip';
import { DrawingDropzone } from './DrawingDropzone';

/**
 * Surface 1 — Showcase / Home (`/`).
 * Communicates Inktrope's core promise within 3–5 seconds with generous whitespace:
 * Editorial tagline + stamps, 4-step visual story strip, single DrawingDropzone invitation,
 * and 3 concise editorial blocks below the fold.
 */
export function ShowcaseHome() {
  const { actors, engineCapabilities, engineHealth, setSurface } = useStudioStore();
  const t = useT();
  const tf = useTFmt();

  useEffect(() => {
    if (typeof window === 'undefined' || !window.location.search) return;
    try {
      const sp = new URLSearchParams(window.location.search);
      if (sp.get('action') === 'upload') {
        const el = document.getElementById('drawing-dropzone');
        el?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    } catch {
      // ignore restricted environments
    }
  }, []);

  const steps = [
    {
      num: '01',
      Icon: PenTool,
      title: t('showcaseStep1Title'),
      desc: t('showcaseStep1Desc'),
    },
    {
      num: '02',
      Icon: LayoutGrid,
      title: t('showcaseStep2Title'),
      desc: t('showcaseStep2Desc'),
    },
    {
      num: '03',
      Icon: ScanLine,
      title: t('showcaseStep3Title'),
      desc: t('showcaseStep3Desc'),
    },
    {
      num: '04',
      Icon: Play,
      title: t('showcaseStep4Title'),
      desc: t('showcaseStep4Desc'),
    },
  ] as const;

  const engineState = engineHealth?.connectionState ?? engineCapabilities.connectionState;
  const engineStampLabel =
    engineState === 'ready'
      ? t('showcaseEngineReadyBadge')
      : engineState === 'degraded'
        ? t('showcaseEngineDegradedBadge')
        : t('shellStatusBadge');
  const engineStampTone =
    engineState === 'ready' ? 'ok' : engineState === 'degraded' ? 'warn' : 'sketch';

  const castBtnLabel =
    actors.length === 1
      ? tf('showcaseGoToCastOne', { count: actors.length })
      : tf('showcaseGoToCastMany', { count: actors.length });

  return (
    <main className="mx-auto flex w-full max-w-5xl flex-1 flex-col gap-12 px-4 py-8 sm:gap-16 sm:px-6 sm:py-12">
      {/* Above the fold: editorial hero, 4-step strip, single primary dropzone */}
      <section className="flex flex-col items-center gap-7 text-center sm:gap-8">
        <PegbarStrip />

        <div className="flex flex-wrap items-center justify-center gap-2">
          <AtelierStamp tone="sketch">{t('showcaseStampOriginal')}</AtelierStamp>
          <AtelierStamp tone="ok">{t('showcaseStampZeroAi')}</AtelierStamp>
        </div>

        <div className="max-w-3xl space-y-4">
          <h1 className="text-3xl font-extrabold leading-tight tracking-tight text-ink-primary [text-wrap:balance] sm:text-5xl">
            {t('brandTagline')}
          </h1>
          <p className="mx-auto max-w-2xl text-sm leading-relaxed text-ink-muted sm:text-base">
            {t('showcaseHeroLead')}
          </p>
        </div>

        {actors.length > 0 && (
          <AtelierButton variant="secondary" size="md" onClick={() => setSurface('cast')}>
            <Users className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
            <span>{castBtnLabel}</span>
            <ArrowRight className="h-4 w-4 shrink-0 text-ink-muted" aria-hidden="true" />
          </AtelierButton>
        )}

        {/* 4-Step Visual Story Strip */}
        <div
          aria-label={t('showcaseStepsTitle')}
          className="atelier-card w-full rounded-3xl px-4 py-5 sm:px-6 sm:py-6"
        >
          <PegbarStrip className="mb-4" />
          <ol className="grid grid-cols-1 gap-3 text-left sm:grid-cols-2 lg:grid-cols-4">
            {steps.map(({ num, Icon, title, desc }) => (
              <li
                key={num}
                className="sketch-guide-frame flex flex-col gap-2 rounded-2xl p-4"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs font-semibold text-ink-muted">{num}</span>
                  <span className="inline-flex h-8 w-8 items-center justify-center rounded-xl border border-line bg-paper text-accent-sketch">
                    <Icon className="h-4 w-4" aria-hidden="true" />
                  </span>
                </div>
                <p className="text-sm font-bold text-ink-primary">{title}</p>
                <p className="text-xs leading-relaxed text-ink-muted">{desc}</p>
              </li>
            ))}
          </ol>
        </div>

        {/* Single primary invitation */}
        <div className="w-full max-w-3xl">
          <DrawingDropzone
            id="drawing-dropzone"
            onActorCreated={() => setSurface('cast')}
          />
        </div>
      </section>

      {/* Below the fold: 3 short editorial blocks */}
      <section className="grid grid-cols-1 gap-5 pb-6 md:grid-cols-3">
        <article className="atelier-card flex flex-col gap-4 rounded-3xl p-6">
          <span className="font-mono text-xs font-semibold text-ink-muted">01</span>
          <h2 className="text-lg font-extrabold tracking-tight text-ink-primary [text-wrap:balance]">
            {t('showcaseBlock1Title')}
          </h2>
          <ul className="space-y-2.5">
            <li className="flex items-start gap-2 text-xs leading-relaxed text-ink-muted sm:text-sm">
              <Check className="mt-0.5 h-4 w-4 shrink-0 text-status-ok" aria-hidden="true" />
              <span>{t('showcaseBlock1Point1')}</span>
            </li>
            <li className="flex items-start gap-2 text-xs leading-relaxed text-ink-muted sm:text-sm">
              <Check className="mt-0.5 h-4 w-4 shrink-0 text-status-ok" aria-hidden="true" />
              <span>{t('showcaseBlock1Point2')}</span>
            </li>
            <li className="flex items-start gap-2 text-xs leading-relaxed text-ink-muted sm:text-sm">
              <Check className="mt-0.5 h-4 w-4 shrink-0 text-status-ok" aria-hidden="true" />
              <span>{t('showcaseBlock1Point3')}</span>
            </li>
          </ul>
        </article>

        <article className="atelier-card flex flex-col gap-4 rounded-3xl p-6">
          <span className="font-mono text-xs font-semibold text-ink-muted">02</span>
          <h2 className="text-lg font-extrabold tracking-tight text-ink-primary [text-wrap:balance]">
            {t('showcaseBlock2Title')}
          </h2>
          <p className="text-xs leading-relaxed text-ink-muted sm:text-sm">
            {t('showcaseBlock2Body')}
          </p>
        </article>

        <article className="atelier-card flex flex-col gap-4 rounded-3xl p-6">
          <div className="flex items-center justify-between gap-2">
            <span className="font-mono text-xs font-semibold text-ink-muted">03</span>
            <ShieldCheck className="h-4 w-4 shrink-0 text-status-ok" aria-hidden="true" />
          </div>
          <h2 className="text-lg font-extrabold tracking-tight text-ink-primary [text-wrap:balance]">
            {t('showcaseBlock3Title')}
          </h2>
          <p className="text-xs leading-relaxed text-ink-muted sm:text-sm">
            {t('showcaseBlock3Body')}
          </p>
          <div className="mt-auto pt-2">
            <AtelierStamp tone={engineStampTone}>{engineStampLabel}</AtelierStamp>
          </div>
        </article>
      </section>
    </main>
  );
}
