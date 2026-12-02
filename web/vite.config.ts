import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Declared here rather than pulling in @types/node. Adding "node" to the
// tsconfig types would also make node globals visible to everything under
// src/, where they do not exist at runtime -- a worse trade than three
// lines. VITE_API_TARGET is how the compose dev profile points the proxy at
// the `app` service instead of localhost.
declare const process: { env: Record<string, string | undefined> };

// Assets are served by Django at /static/, so the bundle must be built with
// that base. Django's whitenoise serves /srv/frontend; see config/settings.py.
//
// The dev server proxies /api to Django instead of enabling CORS. Same-origin
// in development and same-origin in production means there is no CORS code in
// the application at all, and no class of bug that only appears in one of the
// two environments.
export default defineConfig({
  base: "/static/",
  plugins: [react(), tailwindcss()],
  server: {
    host: true,
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.VITE_API_TARGET ?? "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});
