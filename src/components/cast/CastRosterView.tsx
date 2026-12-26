import { useRef, useState } from 'react';
import {
  AlertCircle,
  Cloud,
  Download,
  Loader2,
  Plus,
  Upload,
  X,
} from 'lucide-react';
import { useStudioStore } from '../../store/useStudioStore';
import { useT, useTFmt } from '../../i18n/translations';
import { toUserVaultScope } from '../../types/studio';
import { resetFileInput } from '../../platform/mediaIntakeGate';
import { AtelierButton } from '../ui/AtelierButton';
import { PegbarStrip } from '../ui/PegbarStrip';
import { DrawingDropzone } from '../showcase/DrawingDropzone';
import { ActorCard } from './ActorCard';

/**
 * Surface 2 — My Cast / Cinematic Actor Gallery (`CastRosterView.tsx`).
 * Single-source-of-truth roster backed by guest/user isolated vault storage,
 * `.studio-glass` top command bar, honest cloud sync trigger, and portable `.inktrope.zip` backup.
 */
export default function CastRosterView() {
  const {
    actors,
    activeActorId,
    cloudUser,
    cloudSyncStatus,
    openActorStudio,
    renameActor,
    deleteActor,
    shareActorShowcase,
    setSurface,
    syncCloudNow,
    openAccountModal,
    exportVaultBackup,
    importVaultBackup,
    notify,
  } = useStudioStore();
  const t = useT();
  const tf = useTFmt();

  const importInputRef = useRef<HTMLInputElement | null>(null);
  const [showDropzone, setShowDropzone] = useState(false);
  const [backupBusy, setBackupBusy] = useState<'none' | 'export' | 'import'>('none');
  const [backupError, setBackupError] = useState<string | null>(null);

  const scope = toUserVaultScope(cloudUser?.id ?? 'guest');
  const isSyncing = cloudSyncStatus === 'syncing';

  const countLabel =
    actors.length === 0
      ? t('castCountEmpty')
      : actors.length === 1
        ? tf('castCountOne', { count: actors.length })
        : tf('castCountMany', { count: actors.length });

  const handleCloudAction = () => {
    if (!cloudUser) {
      openAccountModal();
      return;
    }
    void syncCloudNow();
  };

  const handleExportBackup = async () => {
    if (backupBusy !== 'none') return;
    setBackupError(null);
    setBackupBusy('export');
    try {
      await exportVaultBackup();
    } catch (err) {
      setBackupError(err instanceof Error && err.message ? err.message : t('archiveErrInvalidFormat'));
    } finally {
      setBackupBusy('none');
    }
  };

  const handleImportInput = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    resetFileInput(e.target);
    if (!file || backupBusy !== 'none') return;
    setBackupError(null);
    setBackupBusy('import');
    try {
      await importVaultBackup(file);
    } catch (err) {
      setBackupError(err instanceof Error && err.message ? err.message : t('archiveErrInvalidFormat'));
    } finally {
      setBackupBusy('none');
    }
  };

  const handleRenameActor = (actorId: string, nextName: string) => {
    renameActor(actorId, nextName);
    notify(t('castRenamedToast'), 'ok');
  };

  const handleDeleteActor = async (actorId: string) => {
    const target = actors.find((a) => a.id === actorId);
    await deleteActor(actorId);
    if (target) {
      notify(tf('castDeletedToast', { name: target.name }), 'info');
    }
  };

  return (
    <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
      <input
        ref={importInputRef}
        type="file"
        accept=".zip,application/zip"
        onChange={(e) => void handleImportInput(e)}
        className="sr-only"
        aria-hidden="true"
        tabIndex={-1}
      />

      {/* Cinematic .studio-glass command bar */}
      <header className="studio-glass flex flex-col gap-4 rounded-3xl p-4 sm:p-5 lg:flex-row lg:items-center lg:justify-between">
        <div className="space-y-1.5">
          <PegbarStrip align="start" className="mb-1" />
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-2xl font-extrabold tracking-tight text-ink-primary sm:text-3xl">
              {t('castTitle')}
            </h1>
            <span className="rounded-md border border-accent-sketch/40 bg-accent-sketch/10 px-2.5 py-1 font-mono text-xs font-medium text-ink-primary">
              {countLabel}
            </span>
          </div>
          <p className="text-xs leading-relaxed text-ink-muted sm:text-sm">
            {t('castSubtitle')}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {actors.length > 0 && (
            <AtelierButton
              variant={showDropzone ? 'secondary' : 'primary'}
              size="sm"
              onClick={() => setShowDropzone((prev) => !prev)}
            >
              {showDropzone ? (
                <>
                  <X className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{t('castHideDropzoneBtn')}</span>
                </>
              ) : (
                <>
                  <Plus className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{t('castAddDrawingBtn')}</span>
                </>
              )}
            </AtelierButton>
          )}

          <AtelierButton
            variant="secondary"
            size="sm"
            disabled={isSyncing}
            onClick={handleCloudAction}
          >
            {isSyncing ? (
              <Loader2 className="h-4 w-4 shrink-0 animate-spin text-ink-primary" aria-hidden="true" />
            ) : (
              <Cloud className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
            )}
            <span>{t('castSyncCloudBtn')}</span>
          </AtelierButton>

          <AtelierButton
            variant="secondary"
            size="sm"
            disabled={backupBusy !== 'none'}
            onClick={() => void handleExportBackup()}
          >
            {backupBusy === 'export' ? (
              <Loader2 className="h-4 w-4 shrink-0 animate-spin text-ink-primary" aria-hidden="true" />
            ) : (
              <Download className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
            )}
            <span>{t('castExportBackupBtn')}</span>
          </AtelierButton>

          <AtelierButton
            variant="secondary"
            size="sm"
            disabled={backupBusy !== 'none'}
            onClick={() => importInputRef.current?.click()}
          >
            {backupBusy === 'import' ? (
              <Loader2 className="h-4 w-4 shrink-0 animate-spin text-ink-primary" aria-hidden="true" />
            ) : (
              <Upload className="h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
            )}
            <span>{t('castImportBackupBtn')}</span>
          </AtelierButton>
        </div>
      </header>

      {backupError && (
        <div
          role="alert"
          aria-live="assertive"
          className="atelier-pop-in flex items-start justify-between gap-3 rounded-2xl border border-accent-vermilion/60 bg-accent-vermilion/10 px-4 py-3 text-ink-primary"
        >
          <div className="flex min-w-0 items-start gap-2.5">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-ink-primary" aria-hidden="true" />
            <p className="text-xs font-semibold leading-relaxed text-ink-primary">{backupError}</p>
          </div>
          <button
            type="button"
            onClick={() => setBackupError(null)}
            aria-label={t('dropzoneErrorDismissAria')}
            className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-xl text-ink-primary transition-colors hover:bg-paper/70"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      )}

      {showDropzone && actors.length > 0 && (
        <section className="studio-glass atelier-pop-in rounded-3xl p-4 sm:p-5">
          <DrawingDropzone
            compact
            showSampleButton
            onActorCreated={() => setShowDropzone(false)}
          />
        </section>
      )}

      {actors.length === 0 ? (
        <section className="studio-glass mx-auto flex w-full max-w-3xl flex-col items-center gap-6 rounded-3xl px-5 py-9 text-center sm:px-9 sm:py-12">
          <PegbarStrip />
          <div className="max-w-lg space-y-2">
            <h2 className="text-xl font-extrabold tracking-tight text-ink-primary sm:text-2xl">
              {t('castEmptyTitle')}
            </h2>
            <p className="text-xs leading-relaxed text-ink-muted sm:text-sm">
              {t('castEmptyDesc')}
            </p>
          </div>
          <DrawingDropzone compact showSampleButton />
        </section>
      ) : (
        <section className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {actors.map((actor) => (
            <ActorCard
              key={actor.id}
              actor={actor}
              scope={scope}
              isActive={actor.id === activeActorId}
              onOpenStudio={openActorStudio}
              onRename={handleRenameActor}
              onDelete={handleDeleteActor}
              onShare={shareActorShowcase}
              onOpenShare={(shareId) => setSurface('share', shareId)}
              onNotify={notify}
            />
          ))}
        </section>
      )}
    </main>
  );
}
