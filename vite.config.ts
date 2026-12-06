import { defineConfig } from 'vite';
import solidPlugin from 'vite-plugin-solid';
import path from 'path';

import { assetMiddleware } from './scripts/serve-assets.mjs';

export default defineConfig({
  base: '/webgpu-raytracing/',
  publicDir: false,
  plugins: [
    solidPlugin(),
    {
      name: 'prepared-scenes',
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          if (
            req.url?.includes('/assets/scenes/') ||
            req.url?.includes('/assets/environments/')
          )
            void assetMiddleware()(req, res);
          else next();
        });
      },
    },
  ],
  server: {
    port: 3000,
  },
  build: {
    target: 'esnext',
  },
  worker: { format: 'es' },
  resolve: {
    alias: {
      '@assets': path.resolve(__dirname, './assets'),
    },
  },
});
