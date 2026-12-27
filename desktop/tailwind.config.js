/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        brand: {
          DEFAULT: "var(--color-brand)",
          hover: "var(--color-brand-hover)",
          soft: "var(--color-brand-soft)",
          dark: "var(--color-brand-dark)",
        },
        cream: "var(--color-cream)",
        canvas: "var(--color-canvas)",
        subtle: "var(--color-surface-subtle)",
        elevated: "var(--color-surface-elevated)",
        hover: "var(--color-surface-hover)",
        ink: {
          DEFAULT: "var(--color-ink)",
          soft: "var(--color-ink-soft)",
        },
        muted: "var(--color-muted)",
        "nav-muted": "var(--color-nav-muted)",
        hairline: {
          DEFAULT: "var(--color-hairline)",
          strong: "var(--color-hairline-strong)",
        },
        preview: {
          bg: "var(--color-preview-bg)",
          surface: "var(--color-preview-surface)",
          border: "var(--color-preview-border)",
          text: "var(--color-preview-text)",
          muted: "var(--color-preview-muted)",
        },
        domain: {
          compute: "var(--color-domain-compute)",
          storage: "var(--color-domain-storage)",
          ai: "var(--color-domain-ai)",
          sase: "var(--color-domain-sase)",
        },
        danger: {
          DEFAULT: "var(--color-danger)",
          bg: "var(--color-danger-bg)",
          border: "var(--color-danger-border)",
        },
        success: {
          DEFAULT: "var(--color-success)",
          bg: "var(--color-success-bg)",
        },
        warning: {
          DEFAULT: "var(--color-warning)",
          bg: "var(--color-warning-bg)",
        },
        info: {
          DEFAULT: "var(--color-info)",
          bg: "var(--color-info-bg)",
        },
      },
      fontFamily: {
        sans: "var(--font-sans)",
        mono: "var(--font-mono)",
      },
      borderRadius: {
        none: "var(--radius-none)",
        xs: "var(--radius-xs)",
        sm: "var(--radius-sm)",
        md: "var(--radius-md)",
        lg: "var(--radius-lg)",
        pill: "var(--radius-full)",
      },
    },
  },
  plugins: [],
};
