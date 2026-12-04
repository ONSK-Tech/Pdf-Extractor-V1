import React from 'react';
import { createRoot } from 'react-dom/client';
import { createTheme, CssBaseline, ThemeProvider } from '@mui/material';
import '@fontsource-variable/inter';
import App from './App';
import './styles.css';

const theme = createTheme({
  palette: {
    primary: { main: '#5145cd', dark: '#3c33a5' },
    background: { default: '#f5f7fc', paper: '#fff' },
    text: { primary: '#17213b', secondary: '#53617a' },
    divider: '#e4e9f3',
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

createRoot(document.getElementById('root')).render(
  <ThemeProvider theme={theme}>
    <CssBaseline />
    <App />
  </ThemeProvider>,
);
