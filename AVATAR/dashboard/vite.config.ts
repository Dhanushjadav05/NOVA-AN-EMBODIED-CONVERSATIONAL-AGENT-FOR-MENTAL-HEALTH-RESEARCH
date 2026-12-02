import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/audio': 'http://localhost:8000',
      '/lip-sync': 'http://localhost:8000',
      '/api': 'http://localhost:8000',
      '/session': 'http://localhost:8000',
      '/chat': 'http://localhost:8000',
    },
  },
})
