import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    // Proxy API calls to the backend during local dev.
    proxy: {
      // 127.0.0.1 (not localhost) so the target is unambiguously IPv4 —
      // on Windows "localhost" may resolve to ::1 first and miss the API.
      "/api": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/health": { target: "http://127.0.0.1:8000", changeOrigin: true },
    },
  },
  test: {
    environment: "jsdom",
    globals: true,
  },
});
