import { defineConfig } from 'vite'
import path from 'path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [
    // The React and Tailwind plugins are both required for Make, even if
    // Tailwind is not being actively used – do not remove them
    react(),
    tailwindcss(),
  ],
  resolve: {
    alias: {
      // Alias @ to the src directory
      '@': path.resolve(__dirname, './src'),
    },
  },

  build: {
    target: 'es2020',
    rollupOptions: {
      output: {
        manualChunks: {
          // React 核心
          'vendor-react': ['react', 'react-dom', 'react-router'],
          // 3D 可视化 (three.js ~500KB+)
          'vendor-three': ['three', 'react-force-graph-3d', 'three-spritetext'],
          // 图表
          'vendor-charts': ['recharts'],
          // Markdown 渲染
          'vendor-markdown': ['react-markdown', 'remark-gfm'],
        },
      },
    },
    // 提高 chunk 大小警告阈值，减少不必要的警告
    chunkSizeWarningLimit: 1500,
  },

  // File types to support raw imports. Never add .css, .tsx, or .ts files to this.
  assetsInclude: ['**/*.svg', '**/*.csv'],
})
