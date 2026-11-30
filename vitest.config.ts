import { defineConfig, mergeConfig } from 'vitest/config';
import viteConfig from './vite.config';
import type {} from '@vitest/browser/providers/playwright';

export default mergeConfig(
  viteConfig,
  defineConfig({
    test: {
      fileParallelism: false,
      globals: true,
      environment: 'node',
      browser: {
        enabled: true,
        provider: 'playwright',
        headless: true,
        instances: [
          {
            browser: 'chromium',
            launch: {
              channel: process.env.CHROME_CHANNEL ?? 'chrome',
              args: ['--enable-unsafe-webgpu', '--disable-vulkan-surface'],
            },
          },
        ],
      },
    },
  })
);
