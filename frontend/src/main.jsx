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
    meta.setAttribute('content', isDark ? '#0c111d' : '#f5f7fc');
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
      primary: isDark ? { main: '#8b82ff', dark: '#6c62e8' } : { main: '#5145cd', dark: '#3c33a5' },
      background: isDark ? { default: '#0c111d', paper: '#131b2b' } : { default: '#f5f7fc', paper: '#fff' },
      text: isDark ? { primary: '#eef2fb', secondary: '#9aa8c4' } : { primary: '#17213b', secondary: '#53617a' },
      divider: isDark ? '#253149' : '#e4e9f3',
    },
    typography: { fontFamily: '"Inter Variable", system-ui, sans-serif' },
    shape: { borderRadius: 12 },
    components: {
      MuiButton: {
        defaultProps: { disableElevation: true },
        styleOverrides: { root: { textTransform: 'none', fontWeight: 650, borderRadius: 10 } },
      },
      MuiChip: { styleOverrides: { root: { fontWeight: 600 } } },
      MuiPaper: { defaultProps: { elevation: 0 } },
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
