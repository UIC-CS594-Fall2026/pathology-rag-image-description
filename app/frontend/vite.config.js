import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// dev server proxies the API to the local backend; the build is served by the backend itself
export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", port: 5173, proxy: { "/api": "http://127.0.0.1:8600" } },
});
