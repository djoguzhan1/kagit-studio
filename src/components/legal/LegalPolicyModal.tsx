import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from 'react';
import {
  CheckCircle2,
  ExternalLink,
  FileText,
  HardDrive,
  ShieldCheck,
  Trash2,
  X,
} from 'lucide-react';
import { useStudioStore, type LegalTab } from '../../store/useStudioStore';
import { useT, useTFmt } from '../../i18n/translations';
import { useModalA11y } from '../../hooks/useModalA11y';
import {
  clearAllLocalStudioData,
  getStorageUsageEstimate,
} from '../../platform/db';
import { AtelierButton } from '../ui/AtelierButton';
import { PegbarStrip } from '../ui/PegbarStrip';

const LEGAL_TAB_ORDER: readonly LegalTab[] = ['privacy', 'terms', 'storage'];

export default function LegalPolicyModal() {
  const t = useT();
  const tf = useTFmt();
  const {
    legalModalOpen,
    legalTab,
    openLegal,
    closeLegal,
    actors,
  } = useStudioStore();

  const [storage, setStorage] = useState<{
    usedMb: number;
    quotaMb: number | null;
    persisted: boolean;
  }>({ usedMb: 0, quotaMb: null, persisted: false });
  const [confirmClear, setConfirmClear] = useState(false);
  const [clearing, setClearing] = useState(false);
  const tabRefs = useRef<Partial<Record<LegalTab, HTMLButtonElement | null>>>({});

  const handleTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>, currentId: LegalTab) => {
    if (clearing) return;
    const idx = LEGAL_TAB_ORDER.indexOf(currentId);
    let nextId: LegalTab | null = null;
    if (e.key === 'ArrowRight') {
      nextId = LEGAL_TAB_ORDER[(idx + 1) % LEGAL_TAB_ORDER.length];
    } else if (e.key === 'ArrowLeft') {
      nextId = LEGAL_TAB_ORDER[(idx - 1 + LEGAL_TAB_ORDER.length) % LEGAL_TAB_ORDER.length];
    } else if (e.key === 'Home') {
      nextId = LEGAL_TAB_ORDER[0];
    } else if (e.key === 'End') {
      nextId = LEGAL_TAB_ORDER[LEGAL_TAB_ORDER.length - 1];
    }
    if (!nextId) return;
    e.preventDefault();
    openLegal(nextId);
    tabRefs.current[nextId]?.focus();
  };

  const handleSafeClose = useCallback(() => {
    if (clearing) return;
    closeLegal();
  }, [clearing, closeLegal]);

  const dialogRef = useModalA11y<HTMLDivElement>({
    open: legalModalOpen,
    onClose: handleSafeClose,
    closeDisabled: clearing,
    modal: true,
  });

  useEffect(() => {
    if (!legalModalOpen) return undefined;
    let active = true;
    setConfirmClear(false);
    void getStorageUsageEstimate()
      .then((est) => {
        if (active) setStorage(est);
      })
      .catch(() => {
        // Ignore restricted browser storage estimate environments
      });
    return () => {
      active = false;
    };
  }, [legalModalOpen]);

  if (!legalModalOpen) return null;

  const handleClearAllData = async () => {
    if (clearing) return;
    setClearing(true);
    try {
      await clearAllLocalStudioData();
      window.location.reload();
    } catch {
      setClearing(false);
    }
  };

  return (
    <div
      onClick={handleSafeClose}
      className="fixed inset-0 z-[60] flex items-center justify-center bg-black/75 p-3 backdrop-blur-sm sm:p-4"
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="legal-modal-title"
        onClick={(e) => e.stopPropagation()}
        className="atelier-pop-in flex max-h-[calc(100dvh-1.5rem)] w-full max-w-2xl flex-col overflow-hidden rounded-3xl border border-[var(--glass-border)] bg-paper shadow-2xl"
      >
        <div className="shrink-0 pt-2.5">
          <PegbarStrip />
        </div>

        {/* Header */}
        <div className="flex shrink-0 items-center justify-between gap-2 border-b border-line px-5 py-3">
          <div className="min-w-0">
            <h2
              id="legal-modal-title"
              className="flex items-center gap-2 text-base font-extrabold text-ink-primary"
            >
              <ShieldCheck className="h-4 w-4 shrink-0 text-status-ok" aria-hidden="true" />
              <span className="truncate">{t('legalModalTitle')}</span>
            </h2>
            <p className="mt-0.5 text-xs font-medium text-status-ok">
              ● {t('legalZeroCloudBadge')}
            </p>
          </div>
          <AtelierButton
            variant="ghost"
            size="sm"
            iconOnly
            disabled={clearing}
            onClick={handleSafeClose}
            aria-label={t('legalCloseAria')}
          >
            <X className="h-4 w-4 shrink-0" aria-hidden="true" />
          </AtelierButton>
        </div>

        {/* 3 Clean Tabs: Privacy, Terms, Local Storage & Clear */}
        <div
          role="tablist"
          aria-label={t('legalModalTitle')}
          className="flex shrink-0 flex-wrap items-center gap-1.5 border-b border-line px-4 py-2.5 sm:px-5"
        >
          {(
            [
              { id: 'privacy', label: t('legalTabPrivacy'), Icon: ShieldCheck },
              { id: 'terms', label: t('legalTabTerms'), Icon: FileText },
              { id: 'storage', label: t('legalTabStorage'), Icon: HardDrive },
            ] as const
          ).map(({ id, label, Icon }) => {
            const active = legalTab === id;
            return (
              <button
                key={id}
                ref={(el) => {
                  tabRefs.current[id] = el;
                }}
                id={`legal-tab-${id}`}
                type="button"
                role="tab"
                aria-selected={active}
                aria-controls={`legal-tabpanel-${id}`}
                tabIndex={active ? 0 : -1}
                disabled={clearing}
                onClick={() => openLegal(id)}
                onKeyDown={(e) => handleTabKeyDown(e, id)}
                className={`inline-flex min-h-[44px] items-center gap-1.5 whitespace-nowrap rounded-xl border px-3.5 text-xs font-bold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-sketch focus-visible:ring-offset-2 focus-visible:ring-offset-paper ${
                  active
                    ? 'border-accent-sketch/40 bg-accent-sketch/15 text-ink-primary'
                    : 'border-transparent text-ink-muted hover:bg-subtle/75 hover:text-ink-primary'
                }`}
              >
                <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>

        {/* Scrollable Body */}
        <div
          role="tabpanel"
          id={`legal-tabpanel-${legalTab}`}
          aria-labelledby={`legal-tab-${legalTab}`}
          className="min-h-0 flex-1 space-y-3.5 overflow-y-auto p-5 text-xs leading-relaxed text-ink-muted"
        >
          {legalTab === 'privacy' && (
            <>
              <p className="font-medium text-ink-primary">{t('legalPrivacyIntro')}</p>
              <div className="space-y-2.5">
                {[
                  [t('legalPrivacyPoint1Title'), t('legalPrivacyPoint1Body')],
                  [t('legalPrivacyPoint2Title'), t('legalPrivacyPoint2Body')],
                  [t('legalPrivacyPoint3Title'), t('legalPrivacyPoint3Body')],
                  [t('legalPrivacyPoint4Title'), t('legalPrivacyPoint4Body')],
                ].map(([heading, body]) => (
                  <div
                    key={heading}
                    className="space-y-1 rounded-2xl border border-line bg-canvas p-4"
                  >
                    <div className="font-bold text-ink-primary">{heading}</div>
                    <p>{body}</p>
                  </div>
                ))}
              </div>
            </>
          )}

          {legalTab === 'terms' && (
            <div className="space-y-2.5">
              {[
                [t('legalTermsTitle1'), t('legalTermsBody1')],
                [t('legalTermsTitle2'), t('legalTermsBody2')],
                [t('legalTermsTitle3'), t('legalTermsBody3')],
                [t('legalTermsTitle4'), t('legalTermsBody4')],
              ].map(([heading, body]) => (
                <div
                  key={heading}
                  className="space-y-1 rounded-2xl border border-line bg-canvas p-4"
                >
                  <div className="font-bold text-ink-primary">{heading}</div>
                  <p>{body}</p>
                </div>
              ))}
            </div>
          )}

          {legalTab === 'storage' && (
            <>
              <div className="space-y-2 rounded-2xl border border-line bg-canvas p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-bold text-ink-primary">
                    {t('legalStorageUsageLabel')}
                  </span>
                  <span className="font-mono text-xs font-semibold text-ink-primary">
                    {storage.usedMb} MB {storage.quotaMb ? `/ ${storage.quotaMb} MB` : ''} ·{' '}
                    {tf('legalStorageActorsCount', { count: actors.length })}
                  </span>
                </div>
                <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink-primary">
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-status-ok" aria-hidden="true" />
                  <span>
                    {storage.persisted
                      ? t('legalStoragePersisted')
                      : t('legalStorageStandard')}
                  </span>
                </div>
                <p className="text-xs text-ink-muted">{t('legalStorageSafariTip')}</p>
              </div>

              <div className="space-y-3 rounded-2xl border border-accent-vermilion/40 bg-accent-vermilion/10 p-4">
                <div className="flex items-center gap-2 font-bold text-ink-primary">
                  <Trash2 className="h-4 w-4 shrink-0 text-accent-vermilion" aria-hidden="true" />
                  <span>{t('legalClearAllTitle')}</span>
                </div>
                <p className="text-xs text-ink-muted">{t('legalClearAllDesc')}</p>

                {!confirmClear ? (
                  <AtelierButton
                    variant="danger"
                    size="sm"
                    disabled={clearing}
                    onClick={() => setConfirmClear(true)}
                  >
                    {t('legalClearAllBtn')}
                  </AtelierButton>
                ) : (
                  <div className="flex flex-wrap items-center gap-2">
                    <AtelierButton
                      variant="primary"
                      size="sm"
                      disabled={clearing}
                      onClick={() => void handleClearAllData()}
                    >
                      {t('legalClearAllConfirm')}
                    </AtelierButton>
                    <AtelierButton
                      variant="secondary"
                      size="sm"
                      disabled={clearing}
                      onClick={() => setConfirmClear(false)}
                    >
                      {t('legalClearAllCancel')}
                    </AtelierButton>
                  </div>
                )}
              </div>
            </>
          )}
        </div>

        {/* Standalone Policy Links */}
        <div className="flex shrink-0 flex-wrap items-center justify-start gap-2 border-t border-line px-4 py-2 text-xs font-semibold text-ink-muted sm:justify-end sm:px-5">
          <a
            href="/privacy/"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex min-h-[44px] items-center gap-1 rounded-xl px-2.5 transition-colors hover:bg-subtle hover:text-ink-primary"
          >
            <span>{t('legalTabPrivacy')}</span>
            <ExternalLink className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          </a>
          <a
            href="/terms/"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex min-h-[44px] items-center gap-1 rounded-xl px-2.5 transition-colors hover:bg-subtle hover:text-ink-primary"
          >
            <span>{t('legalTabTerms')}</span>
            <ExternalLink className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          </a>
          <a
            href="/guide/"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex min-h-[44px] items-center gap-1 rounded-xl px-2.5 transition-colors hover:bg-subtle hover:text-ink-primary"
          >
            <span>{t('legalGuideLinkLabel')}</span>
            <ExternalLink className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          </a>
        </div>
      </div>
    </div>
  );
}
