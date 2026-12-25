/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The existing FastAPI service (the benchmark/demo server on 8016). The browser only talks to this
// dev server; /api/*, the developer Workbench under /playground/* and the OpenAPI docs are proxied, so the backend needs
// no CORS change and still sees a loopback peer.
const API = "http://127.0.0.1:8016";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": { target: API, changeOrigin: false, rewrite: (path) => path.replace(/^\/api/, "") },
      "/playground": { target: API, changeOrigin: false },
      "/docs": { target: API, changeOrigin: false },
      "/openapi.json": { target: API, changeOrigin: false },
    },
  },
  preview: { host: "127.0.0.1", port: 4173, strictPort: true },
  test: { environment: "jsdom", include: ["src/**/*.test.{ts,tsx}"], restoreMocks: true },
});
