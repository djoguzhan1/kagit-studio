import { Home, Moon, Sun, Users } from 'lucide-react';
import { useStudioStore } from '../../store/useStudioStore';
import { useT } from '../../i18n/translations';
import { BrandEmblem } from '../ui/BrandEmblem';
import { AccountButton } from '../account/AccountButton';

/**
 * Sticky global Atelier Header (`z-30`).
 * Minimal navigation (Showcase / My Cast), one-click theme toggle (`paper` ↔ `cinema`),
 * TR/EN language toggle, and compact AccountButton. Every interactive target >= 44×44px
 * and >= 12px typography with zero horizontal overflow at 390px mobile width.
 */
export function AppHeader() {
  const {
    actors,
    activeSurface,
    theme,
    locale,
    setSurface,
    toggleTheme,
    toggleLocale,
  } = useStudioStore();
  const t = useT();

  const isShowcase = activeSurface === 'showcase';
  const isCast = activeSurface === 'cast';
  const themeLabel = theme === 'paper' ? t('themeToCinemaLabel') : t('themeToPaperLabel');
  const themeAria =
    theme === 'paper' ? t('themeToggleToCinemaAria') : t('themeToggleToPaperAria');

  return (
    <header className="sticky top-0 z-30 shrink-0 w-full border-b border-line bg-paper/95 backdrop-blur-sm">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-2 px-3 sm:px-5">
        {/* Brand home link */}
        <button
          type="button"
          onClick={() => setSurface('showcase')}
          aria-label={t('navHomeAria')}
          className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center gap-2 rounded-xl pr-1 text-left transition-colors hover:opacity-90"
        >
          <BrandEmblem className="h-9 w-9" />
          <span className="hidden text-base font-extrabold tracking-tight text-ink-primary sm:inline">
            Inktrope
          </span>
        </button>

        {/* Clean 2-link primary navigation */}
        <nav aria-label={t('navMainAria')} className="flex items-center gap-1 sm:gap-1.5">
          <button
            type="button"
            onClick={() => setSurface('showcase')}
            aria-current={isShowcase ? 'page' : undefined}
            aria-label={t('navShowcase')}
            className={`inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-xl border px-2.5 text-xs font-bold transition-colors sm:px-3.5 ${
              isShowcase
                ? 'border-line bg-subtle text-ink-primary'
                : 'border-transparent text-ink-muted hover:bg-subtle/60 hover:text-ink-primary'
            }`}
          >
            <Home className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="hidden sm:inline">{t('navShowcase')}</span>
          </button>

          <button
            type="button"
            onClick={() => setSurface('cast')}
            aria-current={isCast ? 'page' : undefined}
            aria-label={t('navCast')}
            className={`inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-xl border px-2.5 text-xs font-bold transition-colors sm:px-3.5 ${
              isCast
                ? 'border-line bg-subtle text-ink-primary'
                : 'border-transparent text-ink-muted hover:bg-subtle/60 hover:text-ink-primary'
            }`}
          >
            <Users className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="hidden sm:inline">{t('navCast')}</span>
            {actors.length > 0 && (
              <span className="hidden rounded-md border border-line bg-paper px-1.5 py-0.5 font-mono text-xs font-medium text-ink-muted md:inline">
                {actors.length}
              </span>
            )}
          </button>
        </nav>

        {/* Global controls: Theme, Locale, Account */}
        <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
          <button
            type="button"
            onClick={toggleTheme}
            aria-label={themeAria}
            title={themeAria}
            className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-xl border border-line bg-canvas px-2.5 text-xs font-semibold text-ink-primary transition-colors hover:bg-subtle md:px-3"
          >
            {theme === 'paper' ? (
              <Moon className="h-4 w-4 shrink-0 text-ink-muted" aria-hidden="true" />
            ) : (
              <Sun className="h-4 w-4 shrink-0 text-status-warn" aria-hidden="true" />
            )}
            <span className="hidden md:inline">{themeLabel}</span>
          </button>

          <button
            type="button"
            onClick={toggleLocale}
            aria-label={t('localeToggleAria')}
            title={t('localeToggleAria')}
            className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-xl border border-line bg-canvas px-2.5 font-mono text-xs font-semibold text-ink-primary transition-colors hover:bg-subtle"
          >
            {locale.toUpperCase()}
          </button>

          <AccountButton compact />
        </div>
      </div>
    </header>
  );
}
