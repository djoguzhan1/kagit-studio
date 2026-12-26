import { forwardRef, type ButtonHTMLAttributes } from 'react';

export type AtelierButtonVariant = 'primary' | 'secondary' | 'ghost' | 'sketch' | 'danger';
export type AtelierButtonSize = 'sm' | 'md' | 'lg';

export interface AtelierButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: AtelierButtonVariant;
  size?: AtelierButtonSize;
  iconOnly?: boolean;
  fullWidth?: boolean;
}

const VARIANT_CLASSES: Record<AtelierButtonVariant, string> = {
  primary:
    'bg-[var(--accent-vermilion-btn)] text-[var(--accent-vermilion-fg)] border border-[var(--accent-vermilion-btn)] hover:brightness-105 active:translate-y-[1px]',
  secondary:
    'bg-paper text-ink-primary border border-line hover:bg-subtle active:translate-y-[1px]',
  ghost:
    'bg-transparent text-ink-muted border border-transparent hover:text-ink-primary hover:bg-subtle/75 active:translate-y-[1px]',
  sketch:
    'bg-accent-sketch/10 text-ink-primary border border-accent-sketch/50 hover:bg-accent-sketch/15 hover:border-accent-sketch/75 active:translate-y-[1px]',
  danger:
    'bg-accent-vermilion/10 text-ink-primary border border-accent-vermilion/60 hover:bg-[var(--accent-vermilion-btn)] hover:text-[var(--accent-vermilion-fg)] hover:border-[var(--accent-vermilion-btn)] active:translate-y-[1px]',
};

const SIZE_CLASSES: Record<AtelierButtonSize, string> = {
  sm: 'min-h-[44px] px-3 py-2 text-xs font-semibold rounded-xl gap-1.5',
  md: 'min-h-[44px] px-4 py-2.5 text-xs font-bold rounded-xl gap-2',
  lg: 'min-h-[48px] px-5 py-3 text-sm font-bold rounded-2xl gap-2',
};

const ICON_ONLY_CLASSES: Record<AtelierButtonSize, string> = {
  sm: 'min-w-[44px] min-h-[44px] p-2 text-xs font-semibold rounded-xl',
  md: 'min-w-[44px] min-h-[44px] p-2.5 text-xs font-bold rounded-xl',
  lg: 'min-w-[48px] min-h-[48px] p-3 text-sm font-bold rounded-2xl',
};

/**
 * Flat editorial Ink & Paper button primitive.
 * Enforces >= 44px touch height and >= 12px typography across all variants and sizes.
 */
export const AtelierButton = forwardRef<HTMLButtonElement, AtelierButtonProps>(
  function AtelierButton(
    {
      variant = 'secondary',
      size = 'md',
      iconOnly = false,
      fullWidth = false,
      type = 'button',
      className = '',
      children,
      ...rest
    },
    ref
  ) {
    const sizeCls = iconOnly ? ICON_ONLY_CLASSES[size] : SIZE_CLASSES[size];
    return (
      <button
        ref={ref}
        type={type}
        className={`inline-flex items-center justify-center whitespace-nowrap transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-sketch focus-visible:ring-offset-2 focus-visible:ring-offset-canvas disabled:pointer-events-none disabled:opacity-55 ${
          fullWidth ? 'w-full' : ''
        } ${VARIANT_CLASSES[variant]} ${sizeCls} ${className}`.trim()}
        {...rest}
      >
        {children}
      </button>
    );
  }
);
