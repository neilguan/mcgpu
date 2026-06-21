import { defineConfig } from 'vite';
import { viteSingleFile } from 'vite-plugin-singlefile';

// ponytail: singlefile produces a single self-contained HTML bundle.
// Simplifies distribution + avoids CORS on WGSL fetch. Add code-splitting
// when bundle size grows measurably.
export default defineConfig({
  plugins: [viteSingleFile()],
  server: {
    host: '0.0.0.0',  // Listen on all interfaces so Chrome on Windows can reach WSL dev server.
    port: 5173,
    strictPort: true,  // Avoid port drift — Chrome bookmark stability.
  },
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
  },
});
