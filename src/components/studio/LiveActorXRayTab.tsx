import { useEffect, useState } from 'react';
import { Eye, ImageOff, Layers, ScanLine } from 'lucide-react';
import type { InktropeActor } from '../../types/studio';
import { useT } from '../../i18n/translations';
import { PegbarStrip } from '../ui/PegbarStrip';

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
 * Pro split studio layout: wide obsidian `.xray-stage-surface` viewport with untouched artwork
 * on `.ink-lightbox-plate` (framed by a glowing dashed purple scan border when X-Ray is ON —
 * zero graphics on top of the artist's drawing!), plus a `360px` glass inspector containing ONE
 * X-Ray switch, 8 honest transparent layer slots, and an emerald eye-tracking slot.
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
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1fr)_360px] lg:items-stretch">
      {/* Left Wide Obsidian Viewport */}
      <section
        data-xray-active={isXRayOn ? 'true' : 'false'}
        className={`xray-stage-surface crop-marks flex flex-col overflow-hidden rounded-3xl border transition-colors ${
          isXRayOn
            ? 'border-accent-sketch/75 shadow-xl shadow-[#A855F7]/20'
            : 'border-line'
        }`}
      >
        <div className="flex items-center justify-between gap-2 border-b border-white/10 bg-[#05050A]/85 px-4 py-2.5">
          <div className="flex items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono text-xs font-medium leading-none ${
                isXRayOn
                  ? 'border-[#C084FC]/55 bg-[#292138] text-[#F4F4F8]'
                  : 'border-white/15 bg-[#161824] text-[#A3A8BD]'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                  isXRayOn ? 'bg-[#C084FC]' : 'bg-[#A3A8BD]'
                }`}
                aria-hidden="true"
              />
              {t('xraySwitchLabel')}
            </span>
          </div>

          <span className="font-mono text-xs font-medium text-[#A3A8BD]">
            {actor.width} × {actor.height}
          </span>
        </div>

        {/* Spacious centered artwork frame — zero graphics drawn over the user's drawing */}
        <div className="flex min-h-[340px] flex-1 items-center justify-center p-5 sm:p-8 lg:min-h-[500px]">
          <div
            className={`w-full max-w-xl rounded-3xl transition-all ${
              isXRayOn
                ? 'border-2 border-dashed border-[#A855F7]/85 p-3 shadow-[0_0_32px_rgba(168,85,247,0.32)]'
                : 'border border-transparent p-0'
            }`}
          >
            {showPreview ? (
              <div className="ink-lightbox-plate flex aspect-[4/3] w-full flex-col items-center justify-center overflow-hidden rounded-2xl border border-[#3B4059] p-4 sm:p-5">
                <PegbarStrip className="mb-2 shrink-0 !text-[#0B0D14]" />
                <img
                  src={previewUrl!}
                  alt={actor.name}
                  onError={() => {
                    setImgFailed(true);
                    onPreviewError?.();
                  }}
                  className="min-h-0 w-full flex-1 object-contain opacity-100"
                />
              </div>
            ) : (
              <div className="flex aspect-[4/3] w-full flex-col items-center justify-center gap-2 rounded-2xl border border-dashed border-[#A855F7]/45 bg-[#0E0F16]/85 px-4 text-center">
                <ImageOff className="h-6 w-6 text-[#A3A8BD]" aria-hidden="true" />
                <span className="text-xs font-medium text-[#A3A8BD]">
                  {previewMissing || imgFailed ? t('castNoPreview') : t('dropzoneValidating')}
                </span>
              </div>
            )}
          </div>
        </div>

        <p className="border-t border-white/10 bg-[#05050A]/85 px-4 py-3 text-center text-xs leading-relaxed text-[#A3A8BD]">
          {isXRayOn ? t('xrayStageHintOn') : t('xrayStageHintOff')}
        </p>
      </section>

      {/* Right Glass Inspector Panel */}
      <aside className="studio-glass flex flex-col gap-5 rounded-3xl p-5 lg:w-[360px]">
        <div className="space-y-3 border-b border-line pb-4">
          <div className="space-y-1">
            <h2 className="flex items-center gap-2 text-base font-extrabold tracking-tight text-ink-primary">
              <Layers className="h-4 w-4 shrink-0 text-accent-sketch" aria-hidden="true" />
              <span>{t('xrayLayersHeading')}</span>
            </h2>
            <p className="text-xs font-medium text-ink-muted">
              {t('studioReadySlotHint')}
            </p>
          </div>

          <button
            type="button"
            role="switch"
            aria-checked={isXRayOn}
            onClick={handleToggle}
            className={`flex min-h-[44px] w-full items-center justify-between gap-3 rounded-xl border px-3.5 py-2 text-xs font-bold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-sketch focus-visible:ring-offset-2 focus-visible:ring-offset-canvas ${
              isXRayOn
                ? 'border-accent-sketch bg-accent-sketch/15 text-ink-primary'
                : 'border-line bg-canvas text-ink-primary hover:bg-subtle'
            }`}
          >
            <span className="inline-flex items-center gap-2">
              <ScanLine className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
              <span>{t('xraySwitchLabel')}</span>
            </span>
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

        {/* 8 Honest Empty Transparent Layer Slots + Emerald Eye-Tracking Slot */}
        {isXRayOn ? (
          <div className="atelier-pop-in flex flex-1 flex-col gap-3.5">
            <div className="grid grid-cols-2 gap-2.5">
              {layerSlots.map((slot, idx) => (
                <div
                  key={slot.id}
                  data-xray-layer={slot.id}
                  className="sketch-guide-frame flex flex-col gap-2 rounded-2xl p-3"
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="font-mono text-xs font-medium text-ink-muted">
                      {String(idx + 1).padStart(2, '0')}
                    </span>
                    <span className="rounded-md border border-line bg-paper px-1.5 py-0.5 font-mono text-xs font-medium text-ink-muted">
                      {slot.optional ? t('xrayLayerOptionalTag') : t('xrayLayerRequiredTag')}
                    </span>
                  </div>
                  <span className="text-xs font-bold leading-snug text-ink-primary">
                    {slot.label}
                  </span>
                </div>
              ))}
            </div>

            <div
              data-xray-eye-slot="true"
              className="mt-auto flex items-start gap-3 rounded-2xl border border-status-ok/55 bg-status-ok/10 p-3.5"
            >
              <span className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-status-ok/50 bg-paper text-status-ok">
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
        ) : (
          <div className="sketch-guide-frame flex flex-1 flex-col items-center justify-center gap-3 rounded-2xl px-5 py-8 text-center">
            <span className="inline-flex h-11 w-11 items-center justify-center rounded-2xl border border-line bg-paper text-accent-sketch">
              <Layers className="h-5 w-5" aria-hidden="true" />
            </span>
            <span className="rounded-md border border-line bg-subtle px-2.5 py-1 font-mono text-xs font-medium text-ink-primary">
              01 — 08
            </span>
            <p className="max-w-[240px] text-xs leading-relaxed text-ink-muted">
              {t('xrayStageHintOff')}
            </p>
          </div>
        )}
      </aside>
    </div>
  );
}
