/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      colors: {
        canvas: 'rgb(var(--bg-canvas-rgb) / <alpha-value>)',
        paper: 'rgb(var(--bg-paper-rgb) / <alpha-value>)',
        subtle: 'rgb(var(--bg-subtle-rgb) / <alpha-value>)',
        line: 'rgb(var(--border-ink-rgb) / <alpha-value>)',
        ink: {
          primary: 'rgb(var(--ink-primary-rgb) / <alpha-value>)',
          muted: 'rgb(var(--ink-muted-rgb) / <alpha-value>)',
        },
        accent: {
          vermilion: 'rgb(var(--accent-vermilion-rgb) / <alpha-value>)',
          sketch: 'rgb(var(--accent-sketch-rgb) / <alpha-value>)',
        },
        status: {
          ok: 'rgb(var(--status-ok-rgb) / <alpha-value>)',
          warn: 'rgb(var(--status-warn-rgb) / <alpha-value>)',
        },
      },
      borderColor: {
        ink: {
          DEFAULT: 'rgb(var(--border-ink-rgb) / <alpha-value>)',
          primary: 'rgb(var(--ink-primary-rgb) / <alpha-value>)',
          muted: 'rgb(var(--ink-muted-rgb) / <alpha-value>)',
        },
      },
    },
  },
  plugins: [],
};
