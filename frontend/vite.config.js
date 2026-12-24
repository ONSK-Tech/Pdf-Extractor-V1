import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const target = env.OCR_API_TARGET || 'http://127.0.0.1:8000';
  const proxy = {
    '^/(?:openapi\\.json|docs|health|languages|extractions(?:/.*)?|inspect|preprocess-preview|extract|translate|feedback|progress/.*|diagnostics/.*|downloads/.*)$': { target, changeOrigin: true },
    '^/api(?:/|$)': {
      target,
      changeOrigin: true,
      rewrite: (path) => path.replace(/^\/api(?=\/|$)/, '') || '/',
    },
  };
  return {
    base: './',
    plugins: [react()],
    server: { proxy },
    preview: { proxy },
    build: {
      sourcemap: false,
      rollupOptions: { output: { manualChunks(id) {
        if (id.includes('/node_modules/')) {
          if (id.includes('/@mui/') || id.includes('/@emotion/')) return 'material-ui';
          return 'vendor';
        }
      } } },
    },
  };
});
