import React, { useEffect, useMemo, useState } from 'react';
import { flushSync } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { createTheme, CssBaseline, ThemeProvider } from '@mui/material';
import '@fontsource-variable/inter';
import App from './App';
import './styles.css';

const THEME_STORAGE_KEY = 'pdf_extractor_theme';

function readInitialMode() {
  try {
    return localStorage.getItem(THEME_STORAGE_KEY) === 'dark' ? 'dark' : 'light';
  } catch {
    return 'light';
  }
}

function syncDocumentTheme(mode) {
  const isDark = mode === 'dark';
  if (isDark) {
    document.documentElement.dataset.theme = 'dark';
  } else {
    delete document.documentElement.dataset.theme;
  }
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) {
    meta.setAttribute('content', isDark ? '#0b1120' : '#f8fafc');
  }
  try {
    localStorage.setItem(THEME_STORAGE_KEY, mode);
  } catch {
    // Ignore storage quota / private-browsing errors.
  }
}

function buildAppTheme(mode) {
  const isDark = mode === 'dark';
  return createTheme({
    palette: {
      mode,
      primary: isDark
        ? { main: '#4f9cf9', dark: '#2f7ee0', light: '#7db7fb', contrastText: '#081224' }
        : { main: '#025ba8', dark: '#022354', light: '#1d74c2', contrastText: '#ffffff' },
      secondary: isDark
        ? { main: '#7aa2d4' }
        : { main: '#022354' },
      background: isDark
        ? { default: '#0b1120', paper: '#111a2e' }
        : { default: '#f8fafc', paper: '#ffffff' },
      text: isDark
        ? { primary: '#eef2f7', secondary: '#94a3b8' }
        : { primary: '#0f172a', secondary: '#475569' },
      divider: isDark ? '#1e2d48' : '#e2e8f0',
      success: isDark ? { main: '#34d399' } : { main: '#0f766e' },
      warning: isDark ? { main: '#f5b74a' } : { main: '#b45309' },
    },
    typography: {
      fontFamily: '"Inter Variable", system-ui, -apple-system, sans-serif',
      h6: { fontWeight: 700, letterSpacing: '-0.02em' },
    },
    shape: { borderRadius: 10 },
    components: {
      MuiButton: {
        defaultProps: { disableElevation: true },
        styleOverrides: {
          root: {
            textTransform: 'none',
            fontWeight: 600,
            borderRadius: 8,
          },
        },
      },
      MuiChip: {
        styleOverrides: {
          root: { fontWeight: 600 },
        },
      },
      MuiPaper: { defaultProps: { elevation: 0 } },
      MuiTab: {
        styleOverrides: {
          root: {
            textTransform: 'none',
            fontWeight: 600,
            minHeight: 42,
            paddingBlock: 8,
          },
        },
      },
    },
  });
}

function Root() {
  const [mode, setMode] = useState(readInitialMode);
  const theme = useMemo(() => buildAppTheme(mode), [mode]);

  useEffect(() => {
    syncDocumentTheme(mode);
  }, [mode]);

  function handleToggleTheme(event) {
    const next = mode === 'dark' ? 'light' : 'dark';
    const applyNextTheme = () => {
      syncDocumentTheme(next);
      setMode(next);
    };

    const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches;
    if (typeof document.startViewTransition !== 'function' || reducedMotion) {
      applyNextTheme();
      return;
    }

    const rect = event?.currentTarget?.getBoundingClientRect?.();
    const x = rect ? rect.left + rect.width / 2 : (event?.clientX ?? window.innerWidth - 40);
    const y = rect ? rect.top + rect.height / 2 : (event?.clientY ?? 40);
    const endRadius = Math.hypot(
      Math.max(x, window.innerWidth - x),
      Math.max(y, window.innerHeight - y),
    );

    const rootStyle = document.documentElement.style;
    rootStyle.setProperty('--wipe-x', `${x}px`);
    rootStyle.setProperty('--wipe-y', `${y}px`);
    rootStyle.setProperty('--wipe-r', `${endRadius}px`);

    const transition = document.startViewTransition(() => {
      flushSync(applyNextTheme);
    });
    transition?.finished?.finally?.(() => {
      rootStyle.removeProperty('--wipe-x');
      rootStyle.removeProperty('--wipe-y');
      rootStyle.removeProperty('--wipe-r');
    });
  }

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <App themeMode={mode} onToggleTheme={handleToggleTheme} />
    </ThemeProvider>
  );
}

createRoot(document.getElementById('root')).render(<Root />);
