import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

/**
 * Strips legacy `.woff` fallback sources from `@fontsource/*.css` at build/transform time
 * while preserving 100% of `.woff2` Latin + Turkish (`latin-ext`) font faces.
 */
function stripLegacyWoffSources(): Plugin {
  return {
    name: 'inktrope-strip-legacy-woff',
    enforce: 'pre',
    transform(code, id) {
      const cleanId = id.split('?')[0].replace(/\\/g, '/');
      if (!cleanId.includes('@fontsource') || !cleanId.endsWith('.css')) return null;
      const next = code
        .replace(/,\s*url\([^)]+\.woff\)\s*format\(['"]woff['"]\)/g, '')
        .replace(/url\([^)]+\.woff\)\s*format\(['"]woff['"]\)\s*,\s*/g, '');
      return next === code ? null : { code: next, map: null };
    },
  };
}

const CHUNK_GROUPS: Record<string, readonly string[]> = {
  'studio-types': [
    '/src/types/studio.ts',
    '/src/types/film.ts',
    '/src/types/masterRig.ts',
  ],
  'i18n-dict': ['/src/i18n/translations.ts'],
  'worker-clients': [
    '/src/engine/rigWorkerClient.ts',
    '/src/engine/paperWorkerClient.ts',
  ],
  'studio-state-core': [
    '/src/store/useStudioStore.ts',
    '/src/engine/db.ts',
    '/src/engine/cloudSync.ts',
    '/src/engine/soundEngine.ts',
    '/src/engine/deviceTierEngine.ts',
    '/src/engine/tourConfig.ts',
    '/src/engine/timelapseRecorder.ts',
    '/src/engine/starterFlipbookShell.ts',
    '/src/engine/starterFlipbook.ts',
    '/src/engine/videoExportEngine.ts',
    '/src/engine/sampleHeroAsset.ts',
  ],
  'mesh-topology-core': [
    '/src/engine/conformingMeshEngine.ts',
    '/src/engine/socketInpaint.ts',
    '/src/engine/dualQuatSkinning.ts',
    '/src/engine/universalCreatureRig.ts',
    '/src/engine/normalMapEngine.ts',
    '/src/engine/renderParitySpec.ts',
  ],
  'webgl-raster-core': [
    '/src/engine/webglResourcePool.ts',
    '/src/engine/cpuRasterizer.ts',
    '/src/engine/webglSkinnedRenderer.ts',
    '/src/engine/pinLayoutUtils.ts',
    '/src/engine/arapSolver.ts',
    '/src/engine/verletPhysics.ts',
  ],
  'rig-character-core': [
    '/src/engine/skeletonSkinEngine.ts',
    '/src/engine/characterIntakeEngine.ts',
    '/src/engine/turnaroundSlicer.ts',
    '/src/engine/viewRigBlender.ts',
    '/src/engine/cartoonMotionEngine.ts',
  ],
  'audio-mocap-core': [
    '/src/engine/filmMocapLipSync.ts',
    '/src/engine/audioEngine.ts',
    '/src/engine/liveAudioStudio.ts',
  ],
  'media-export-core': [
    '/src/engine/frameComposite.ts',
    '/src/engine/brushTextures.ts',
    '/src/engine/cameraEngine.ts',
    '/src/engine/exportEngine.ts',
    '/src/engine/zipBuilder.ts',
    '/src/engine/shareCodec.ts',
  ],
  'puppet-warp-core': [
    '/src/engine/meshWarpEngine.ts',
    '/src/engine/puppetEngine.ts',
    '/src/engine/starterPresets.ts',
  ],
  'film-25d-core': [
    '/src/engine/film25dEngine.ts',
    '/src/engine/filmFoleyEngine.ts',
    '/src/engine/kagit25dPipeline.ts',
  ],
  'storybook-worlds': [
    '/src/engine/storybookWorlds.ts',
  ],
  'studio-ui-kit': [
    '/src/components/ui/KeycapButton.tsx',
    '/src/components/ui/Studio3DControls.tsx',
    '/src/components/ui/AnimatedStudioIcons.tsx',
    '/src/components/ui/BrandEmblem.tsx',
    '/src/components/desk/DeskLamp3D.tsx',
    '/src/components/desk/StudioDrawer.tsx',
    '/src/utils/pointerCapture.ts',
    '/src/hooks/useModalA11y.ts',
    '/src/hooks/useManagedRafLoop.ts',
  ],
};

function resolveManualChunk(rawId: string): string | undefined {
  const id = rawId.split('?')[0].replace(/\\/g, '/');
  if (id.includes('/node_modules/')) {
    if (/\/node_modules\/(react|react-dom|scheduler|zustand|idb-keyval)\//.test(id)) {
      return 'react-vendor';
    }
    if (id.includes('/node_modules/lucide-react/')) {
      return 'icons-vendor';
    }
    if (id.includes('/node_modules/mp4-muxer/')) {
      return 'mp4-vendor';
    }
    return undefined;
  }

  for (const [chunkName, suffixes] of Object.entries(CHUNK_GROUPS)) {
    for (let i = 0; i < suffixes.length; i++) {
      if (id.endsWith(suffixes[i])) {
        return chunkName;
      }
    }
  }
  return undefined;
}

export default defineConfig({
  plugins: [stripLegacyWoffSources(), react()],
  worker: {
    format: 'es',
  },
  build: {
    target: 'es2022',
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: resolveManualChunk,
      },
    },
  },
});
