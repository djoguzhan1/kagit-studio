import { useEffect, useState } from 'react';
import { Eye, ImageOff, Layers, ScanLine } from 'lucide-react';
import type { InktropeActor } from '../../types/studio';
import { useT } from '../../i18n/translations';
import { AtelierStamp } from '../ui/AtelierStamp';

export interface LiveActorXRayTabProps {
  actor: InktropeActor;
  previewUrl: string | null;
  previewMissing: boolean;
  defaultXRayOn?: boolean;
  xrayOn?: boolean;
  onToggleXRay?: (next: boolean) => void;
  onPreviewError?: () => void;
}

/**
 * Studio Tab 2 — Live Actor & X-Ray (`Gate-2` Empty Engine Slot).
 * Strictly contains ONE elegant X-Ray switch button and an honest empty slot overview
 * of the 8 planned transparent layers + eye-tracking slot.
 * Zero engineering parameters, zero sliders, zero fake bone drawings, zero fake animation.
 */
export function LiveActorXRayTab({
  actor,
  previewUrl,
  previewMissing,
  defaultXRayOn = false,
  xrayOn,
  onToggleXRay,
  onPreviewError,
}: LiveActorXRayTabProps) {
  const t = useT();
  const [internalXRay, setInternalXRay] = useState(defaultXRayOn);
  const [imgFailed, setImgFailed] = useState(false);

  useEffect(() => {
    setImgFailed(false);
  }, [previewUrl]);

  const showPreview = Boolean(previewUrl && !imgFailed);

  const isXRayOn = xrayOn !== undefined ? xrayOn : internalXRay;

  const handleToggle = () => {
    const next = !isXRayOn;
    if (onToggleXRay) {
      onToggleXRay(next);
    } else {
      setInternalXRay(next);
    }
  };

  const layerSlots = [
    { id: 'backHair', label: t('xrayLayerBackHair'), optional: false },
    { id: 'leftLeg', label: t('xrayLayerLeftLeg'), optional: false },
    { id: 'rightLeg', label: t('xrayLayerRightLeg'), optional: false },
    { id: 'torso', label: t('xrayLayerTorso'), optional: false },
    { id: 'leftArm', label: t('xrayLayerLeftArm'), optional: false },
    { id: 'rightArm', label: t('xrayLayerRightArm'), optional: false },
    { id: 'head', label: t('xrayLayerHead'), optional: false },
    { id: 'heldProp', label: t('xrayLayerHeldProp'), optional: true },
  ] as const;

  return (
    <div className="space-y-6">
      <section className="atelier-card space-y-5 rounded-3xl p-5 sm:p-7">
        {/* Top bar with ONE elegant X-Ray switch */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <AtelierStamp tone={isXRayOn ? 'sketch' : 'ink'}>
              {t('xraySwitchLabel')}
            </AtelierStamp>
            <span className="text-xs font-medium text-ink-muted">
              {t('studioReadySlotHint')}
            </span>
          </div>

          <button
            type="button"
            role="switch"
            aria-checked={isXRayOn}
            onClick={handleToggle}
            className={`inline-flex min-h-[44px] items-center gap-2.5 rounded-xl border px-4 py-2 text-xs font-bold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-sketch focus-visible:ring-offset-2 focus-visible:ring-offset-canvas ${
              isXRayOn
                ? 'border-accent-sketch bg-accent-sketch/15 text-ink-primary'
                : 'border-line bg-canvas text-ink-primary hover:bg-subtle'
            }`}
          >
            <ScanLine className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
            <span>{t('xraySwitchLabel')}</span>
            <span
              aria-hidden="true"
              className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors ${
                isXRayOn
                  ? 'border-accent-sketch bg-accent-sketch'
                  : 'border-ink-muted bg-subtle'
              }`}
            >
              <span
                className={`inline-block h-3.5 w-3.5 rounded-full transition-transform ${
                  isXRayOn ? 'translate-x-4 bg-paper' : 'translate-x-0.5 bg-ink-muted'
                }`}
              />
            </span>
          </button>
        </div>

        {/* Spacious centered stage frame */}
        <div
          data-xray-active={isXRayOn ? 'true' : 'false'}
          className={`mx-auto flex aspect-[4/3] w-full max-w-2xl items-center justify-center overflow-hidden rounded-3xl p-5 transition-colors ${
            isXRayOn
              ? 'sketch-guide-frame border-accent-sketch/70 bg-accent-sketch/5'
              : 'border border-line bg-canvas'
          }`}
        >
          {showPreview ? (
            <div className="ink-lightbox-plate flex h-full w-full items-center justify-center rounded-2xl border border-line/70 p-3">
              <img
                src={previewUrl!}
                alt={actor.name}
                onError={() => {
                  setImgFailed(true);
                  onPreviewError?.();
                }}
                className={`h-full w-full object-contain transition-opacity ${
                  isXRayOn ? 'opacity-90' : 'opacity-100'
                }`}
              />
            </div>
          ) : (
            <div className="sketch-guide-frame flex h-full w-full flex-col items-center justify-center gap-2 rounded-2xl px-4 text-center">
              <ImageOff className="h-6 w-6 text-ink-muted" aria-hidden="true" />
              <span className="text-xs font-medium text-ink-muted">
                {previewMissing || imgFailed ? t('castNoPreview') : t('dropzoneValidating')}
              </span>
            </div>
          )}
        </div>

        <p className="mx-auto max-w-xl text-center text-xs leading-relaxed text-ink-muted sm:text-sm">
          {isXRayOn ? t('xrayStageHintOn') : t('xrayStageHintOff')}
        </p>

        {/* Honest empty layer slot summary revealed when X-Ray is ON */}
        {isXRayOn && (
          <div className="atelier-pop-in space-y-4 border-t border-line pt-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="flex items-center gap-2 text-base font-extrabold tracking-tight text-ink-primary">
                <Layers className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
                <span>{t('xrayLayersHeading')}</span>
              </h2>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {layerSlots.map((slot, idx) => (
                <div
                  key={slot.id}
                  data-xray-layer={slot.id}
                  className="sketch-guide-frame flex flex-col gap-2 rounded-2xl p-3.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-medium text-ink-muted">
                      {String(idx + 1).padStart(2, '0')}
                    </span>
                    <span className="rounded-md border border-line bg-paper px-2 py-0.5 font-mono text-xs font-medium text-ink-muted">
                      {slot.optional ? t('xrayLayerOptionalTag') : t('xrayLayerRequiredTag')}
                    </span>
                  </div>
                  <span className="text-xs font-bold text-ink-primary">{slot.label}</span>
                </div>
              ))}
            </div>

            <div
              data-xray-eye-slot="true"
              className="sketch-guide-frame flex items-start gap-3 rounded-2xl p-4"
            >
              <span className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-line bg-paper text-accent-sketch">
                <Eye className="h-5 w-5" aria-hidden="true" />
              </span>
              <div className="min-w-0 space-y-0.5">
                <p className="text-sm font-bold text-ink-primary">{t('xrayEyeTrackTitle')}</p>
                <p className="text-xs leading-relaxed text-ink-muted">
                  {t('xrayEyeTrackDesc')}
                </p>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
