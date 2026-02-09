import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/ws": {
        target: "ws://localhost:8420",
        ws: true,
      },
      "/api": {
        target: "http://localhost:8420",
      },
      "/audio": {
        target: "http://localhost:8420",
      },
    },
  },
});
