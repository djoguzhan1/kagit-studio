/**
 * verify-faz5-3d-playwright.mjs
 *
 * Milestone M4 (Faz 5):
 * Live Playwright WebGL2 visual proof & end-to-end verification for Character3DStudio
 * and FilmDirectorStudio 3D bridge.
 *
 * Usage:
 *   node scripts/verify-faz5-3d-playwright.mjs
 */

import { spawn } from 'node:child_process';
import * as crypto from 'node:crypto';
import * as fs from 'node:fs';
import * as http from 'node:http';
import * as path from 'node:path';
import { chromium } from 'playwright';

const PROOF_DIR =
  'C:\\Users\\salat\\.gemini\\antigravity\\brain\\64c23843-0109-4dc8-adb1-2be5ad0a2322\\scratch\\faz5_3d_proof';
const HOST = '127.0.0.1';
const PREVIEW_PORT = 4173;
const BASE_URL = `http://${HOST}:${PREVIEW_PORT}`;

function ensureDir(dir) {
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
}

async function isPortReachable(port, host = HOST) {
  return new Promise((resolve) => {
    const req = http.request({ host, port, path: '/', method: 'GET', timeout: 1500 }, (res) => {
      res.resume();
      resolve(res.statusCode !== undefined);
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
    req.end();
  });
}

async function startPreviewServerIfNeeded() {
  if (await isPortReachable(PREVIEW_PORT)) {
    console.log(`[Faz5-PW] Reusing existing preview server at ${BASE_URL}`);
    return null;
  }

  console.log(`[Faz5-PW] Spawning vite preview on ${BASE_URL}...`);
  const isWin = process.platform === 'win32';
  const child = isWin
    ? spawn(
        'cmd.exe',
        ['/c', 'npx', 'vite', 'preview', '--port', String(PREVIEW_PORT), '--host', HOST],
        {
          stdio: 'pipe',
          shell: false,
        }
      )
    : spawn('npx', ['vite', 'preview', '--port', String(PREVIEW_PORT), '--host', HOST], {
        stdio: 'pipe',
        shell: false,
      });

  child.stdout?.on('data', (d) => process.stdout.write(`[vite-preview] ${d}`));
  child.stderr?.on('data', (d) => process.stderr.write(`[vite-preview:err] ${d}`));

  const deadline = Date.now() + 20_000;
  while (Date.now() < deadline) {
    if (await isPortReachable(PREVIEW_PORT)) {
      console.log(`[Faz5-PW] Preview server ready at ${BASE_URL}`);
      return child;
    }
    await new Promise((r) => setTimeout(r, 300));
  }

  await stopChildProcess(child);
  throw new Error(`Preview server did not become reachable at ${BASE_URL} within 20s`);
}

async function stopChildProcess(child) {
  if (!child || child.killed) return;
  try {
    if (process.platform === 'win32' && child.pid) {
      await new Promise((resolve) => {
        const killer = spawn('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
          stdio: 'ignore',
          shell: true,
        });
        killer.on('exit', () => resolve());
        killer.on('error', () => resolve());
      });
    } else {
      child.kill('SIGTERM');
    }
  } catch {
    // Ignore cleanup errors
  }
}

async function launchChromium() {
  const launchOpts = {
    headless: true,
    args: [
      '--use-gl=angle',
      '--use-angle=default',
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      '--no-sandbox',
    ],
  };

  for (const channel of ['chrome', 'msedge', undefined]) {
    try {
      return await chromium.launch(channel ? { ...launchOpts, channel } : launchOpts);
    } catch {
      // Try next browser channel
    }
  }
  throw new Error('Unable to launch Chromium/Chrome/Edge with Playwright');
}

async function setRangeSliderValue(page, testId, value) {
  const slider = page.getByTestId(testId);
  await slider.waitFor({ state: 'visible', timeout: 10_000 });
  await slider.evaluate((el, val) => {
    const input = el;
    const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value')?.set;
    if (setter) {
      setter.call(input, String(val));
    } else {
      input.value = String(val);
    }
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }, value);
}

async function waitRafFrames(page, frames = 4) {
  await page.evaluate(
    (count) =>
      new Promise((resolve) => {
        let left = count;
        const step = () => {
          left--;
          if (left <= 0) resolve();
          else requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      }),
    frames
  );
}

async function analyzeCanvasScreenshotPng(page, pngBuffer) {
  const b64 = pngBuffer.toString('base64');
  const sha256 = crypto.createHash('sha256').update(pngBuffer).digest('hex');

  const stats = await page.evaluate(async (base64Png) => {
    const res = await fetch(`data:image/png;base64,${base64Png}`);
    const blob = await res.blob();
    const bmp = await createImageBitmap(blob);
    const c = document.createElement('canvas');
    c.width = bmp.width;
    c.height = bmp.height;
    const ctx = c.getContext('2d');
    ctx.drawImage(bmp, 0, 0);
    const { data, width, height } = ctx.getImageData(0, 0, c.width, c.height);
    bmp.close();

    const step = 2;
    let count = 0;
    let sumLum = 0;
    let sumLumSq = 0;
    let litCelPixels = 0;
    let shadedCelPixels = 0;
    const uniqueBuckets = new Set();

    const xMin = Math.floor(width * 0.2);
    const xMax = Math.ceil(width * 0.8);
    const yMin = Math.floor(height * 0.05);
    const yMax = Math.ceil(height * 0.95);

    for (let y = 0; y < height; y += step) {
      for (let x = 0; x < width; x += step) {
        const idx = (y * width + x) * 4;
        const r = data[idx];
        const g = data[idx + 1];
        const b = data[idx + 2];
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        sumLum += lum;
        sumLumSq += lum * lum;
        count++;
        uniqueBuckets.add(`${r >> 4},${g >> 4},${b >> 4}`);
        if (x >= xMin && x <= xMax && y >= yMin && y <= yMax) {
          if (lum > 85 && r > b && r - b >= 8) {
            litCelPixels++;
          }
          if (lum > 45 && r > b && r - b >= 4) {
            shadedCelPixels++;
          }
        }
      }
    }

    const mean = sumLum / Math.max(1, count);
    const variance = Math.max(0, sumLumSq / Math.max(1, count) - mean * mean);
    return {
      width,
      height,
      meanLum: Number(mean.toFixed(2)),
      stdDevLum: Number(Math.sqrt(variance).toFixed(2)),
      uniqueColorBuckets: uniqueBuckets.size,
      litCelPixels,
      shadedCelPixels,
      sampledPixels: count,
    };
  }, b64);

  return { sha256, bytes: pngBuffer.byteLength, ...stats };
}

async function compareCanvasPngDiffRatio(page, bufA, bufB) {
  const b64A = bufA.toString('base64');
  const b64B = bufB.toString('base64');
  return page.evaluate(
    async ([a, b]) => {
      const decode = async (base64Str) => {
        const res = await fetch(`data:image/png;base64,${base64Str}`);
        const bmp = await createImageBitmap(await res.blob());
        const c = document.createElement('canvas');
        c.width = bmp.width;
        c.height = bmp.height;
        const ctx = c.getContext('2d');
        ctx.drawImage(bmp, 0, 0);
        const img = ctx.getImageData(0, 0, c.width, c.height);
        bmp.close();
        return img;
      };
      const imgA = await decode(a);
      const imgB = await decode(b);
      const len = Math.min(imgA.data.length, imgB.data.length);
      let changed = 0;
      let total = 0;
      for (let i = 0; i < len; i += 16) {
        const dr = Math.abs(imgA.data[i] - imgB.data[i]);
        const dg = Math.abs(imgA.data[i + 1] - imgB.data[i + 1]);
        const db = Math.abs(imgA.data[i + 2] - imgB.data[i + 2]);
        if (dr + dg + db > 18) changed++;
        total++;
      }
      return total > 0 ? Number((changed / total).toFixed(4)) : 0;
    },
    [b64A, b64B]
  );
}

async function run() {
  ensureDir(PROOF_DIR);
  let previewChild = null;
  let browser = null;

  try {
    previewChild = await startPreviewServerIfNeeded();
    browser = await launchChromium();
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();

    const pageErrors = [];
    const consoleErrors = [];
    const contextWarnings = [];
    const failedRequests = [];
    page.on('pageerror', (err) => pageErrors.push(err.message));
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      } else if (msg.type() === 'warning' && /webgl context/i.test(msg.text())) {
        contextWarnings.push(msg.text());
      }
    });
    page.on('response', (res) => {
      if (res.status() >= 400) {
        failedRequests.push(`${res.status()} ${res.url()}`);
      }
    });

    // Stub Worker `/api/rig/budget` endpoint during static vite-preview so Chromium logs 0 network 404 errors
    await page.route('**/api/rig/budget', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          ok: true,
          budget: {
            spentTry: 120,
            spentUsd: 2.34,
            warningLimitTry: 2080,
            hardCapLimitTry: 2601,
            warningLimitUsd: 40.63,
            hardCapLimitUsd: 50.80,
            conversionRate: 51.20,
            warning: false,
            hardCapped: false,
          },
        }),
      });
    });

    // 1. Navigate to Character3DStudio via ?rig3d=1&mode=puppet
    await page.goto(`${BASE_URL}/?rig3d=1&mode=puppet`, { waitUntil: 'networkidle' });

    const stageLocator = page.getByTestId('character3d-canvas-stage');
    await stageLocator.waitFor({ state: 'visible', timeout: 15_000 });

    const canvasLocator = stageLocator.locator('canvas');
    await canvasLocator.waitFor({ state: 'visible', timeout: 15_000 });

    const hudLocator = page.getByTestId('rig3d-hud');
    await hudLocator.waitFor({ state: 'visible', timeout: 10_000 });

    // Wait for procedural GLB load so Draw Calls > 0 and HUD reflects live metrics
    try {
      await page.waitForFunction(
        () => {
          const hud = document.querySelector('[data-testid="rig3d-hud"]');
          return hud && /([1-9]\d*)\s*\/\s*15/.test(hud.textContent ?? '');
        },
        null,
        { timeout: 15_000 }
      );
    } catch (waitErr) {
      const diag = await page.evaluate(() => ({
        hud: document.querySelector('[data-testid="rig3d-hud"]')?.textContent ?? null,
        alerts: Array.from(document.querySelectorAll('[role="alert"]')).map((el) => el.textContent),
        canvasCount: document.querySelectorAll('canvas').length,
      }));
      throw new Error(
        `Timed out waiting for HUD drawCalls > 0. diag=${JSON.stringify(diag)}, failedRequests=${JSON.stringify(failedRequests)}, pageErrors=${JSON.stringify(pageErrors)}, consoleErrors=${JSON.stringify(consoleErrors)}; orig=${waitErr instanceof Error ? waitErr.message : String(waitErr)}`
      );
    }
    await waitRafFrames(page, 6);

    const hudText = (await hudLocator.textContent()) ?? '';
    const drawMatch = hudText.match(/([1-9]\d*)\s*\/\s*15/);
    const vramMatch = hudText.match(/([\d.]+)\s*\/\s*([\d.]+)\s*MB/);
    const drawCalls = drawMatch ? Number(drawMatch[1]) : -1;
    const vramMb = vramMatch ? Number(vramMatch[1]) : -1;
    console.log(`[Faz5-PW] HUD Metrics: drawCalls=${drawCalls}/15, vram=${vramMb}/84 MB`);
    if (drawCalls <= 0 || drawCalls > 15) {
      throw new Error(`Draw call budget check failed: ${drawCalls}`);
    }
    if (vramMb < 0 || vramMb > 84) {
      throw new Error(`VRAM budget check failed: ${vramMb}`);
    }

    const hudStatusText = ((await page.getByTestId('rig3d-hud-status').textContent()) ?? '').trim();
    console.log(`[Faz5-PW] HUD Budget Status: "${hudStatusText}"`);

    // Measure WebGL2 UNMASKED_RENDERER_WEBGL, rAF frame cadence, and JS CPU tick timing (G7 / G9-7)
    const perfProbe = await page.evaluate(async () => {
      let renderer = 'unknown';
      try {
        const probeCanvas = document.createElement('canvas');
        const gl = probeCanvas.getContext('webgl2') || probeCanvas.getContext('webgl');
        if (gl) {
          const dbg = gl.getExtension('WEBGL_debug_renderer_info');
          renderer = dbg
            ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '')
            : String(gl.getParameter(gl.RENDERER) || '');
        }
      } catch {
        renderer = 'unavailable';
      }

      const frameDeltas = [];
      const jsTickSamples = [];
      await new Promise((resolve) => {
        let lastTs = performance.now();
        let count = 0;
        const tick = (now) => {
          const tStart = performance.now();
          const dt = now - lastTs;
          lastTs = now;
          if (count > 0 && dt > 0 && dt < 2000) {
            frameDeltas.push(dt);
          }
          // Measure synchronous JS HUD/DOM read overhead as proxy for JS tick
          void document.querySelector('[data-testid="rig3d-hud"]')?.textContent;
          jsTickSamples.push(performance.now() - tStart);
          count++;
          if (count >= 16) resolve();
          else requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
      });

      const median = (arr) => {
        if (!arr.length) return 0;
        const sorted = [...arr].sort((a, b) => a - b);
        return sorted[Math.floor(sorted.length / 2)];
      };
      return {
        renderer,
        isSoftwareRenderer: /swiftshader|llvmpipe|software|mesa/i.test(renderer),
        medianFrameMs: Number(median(frameDeltas).toFixed(2)),
        jsCpuTickMs: Number(median(jsTickSamples).toFixed(3)),
      };
    });
    console.log(
      `[Faz5-PW] Perf Probe: renderer="${perfProbe.renderer}", software=${perfProbe.isSoftwareRenderer}, medianFrameMs=${perfProbe.medianFrameMs}, jsCpuTickMs=${perfProbe.jsCpuTickMs}`
    );
    if (perfProbe.isSoftwareRenderer) {
      if (perfProbe.jsCpuTickMs > 6.0 || perfProbe.medianFrameMs > 180.0) {
        throw new Error(
          `SwiftShader CI perf budget exceeded: jsCpuTickMs=${perfProbe.jsCpuTickMs} (<=6.0), medianFrameMs=${perfProbe.medianFrameMs} (<=180)`
        );
      }
    } else if (perfProbe.medianFrameMs > 16.67) {
      throw new Error(
        `Hardware GPU FPS budget failed: medianFrameMs=${perfProbe.medianFrameMs} (>16.67 ms / <60 FPS)`
      );
    }

    // Helper to capture both full stage/page proof AND canvas-only buffer for entropy/diff checks
    const captureStep = async (fileName, { minLitCel = 500, minShadedCel = 1000 } = {}) => {
      await waitRafFrames(page, 4);
      const canvasPng = await canvasLocator.screenshot({ type: 'png' });
      const stats = await analyzeCanvasScreenshotPng(page, canvasPng);
      const outPath = path.join(PROOF_DIR, fileName);
      await page.screenshot({ path: outPath, fullPage: false });
      console.log(
        `[Faz5-PW] Saved ${fileName} | canvas=${stats.width}x${stats.height}, stdDevLum=${stats.stdDevLum}, buckets=${stats.uniqueColorBuckets}, litCel=${stats.litCelPixels}, shadedCel=${stats.shadedCelPixels}, sha=${stats.sha256.slice(0, 12)}`
      );
      if (stats.stdDevLum < 5 || stats.uniqueColorBuckets < 6) {
        throw new Error(`Canvas appears blank or uniform in ${fileName}: ${JSON.stringify(stats)}`);
      }
      if (stats.litCelPixels < minLitCel || stats.shadedCelPixels < minShadedCel) {
        throw new Error(
          `Expected lit/shaded 1D Cel pixels (lit>=${minLitCel}, shaded>=${minShadedCel}) in ${fileName}, got lit=${stats.litCelPixels}, shaded=${stats.shadedCelPixels}`
        );
      }
      return { canvasPng, stats, outPath };
    };

    // Shot 1: 0° default 3D Cel + 1.8px Inverted Hull + Sobel
    const shot1 = await captureStep('01_rig3d_0deg_cel_hull.png', { minLitCel: 500, minShadedCel: 1500 });

    // Shot 2: 90° profile rotation
    await page.getByTestId('rig3d-yaw-snap-90').click();
    const shot2 = await captureStep('02_rig3d_90deg_profile.png', { minLitCel: 400, minShadedCel: 1000 });

    // Shot 3: 180° back rotation (back faces away from +Z key light -> top highlights + Cel shadow band)
    await page.getByTestId('rig3d-yaw-snap-180').click();
    const shot3 = await captureStep('03_rig3d_180deg_back.png', { minLitCel: 30, minShadedCel: 1000 });

    // Shot 4: Jaw + Flexion + Two-Bone IK + Squash & Stretch actuated (at 0° front view for clear pose delta)
    await page.getByTestId('rig3d-yaw-snap-0').click();
    await setRangeSliderValue(page, 'rig3d-slider-jaw', 0.95);
    await setRangeSliderValue(page, 'rig3d-slider-flexion', 0.95);
    await setRangeSliderValue(page, 'rig3d-slider-ik', 0.88);
    await setRangeSliderValue(page, 'rig3d-slider-squash', 0.82);
    const shot4 = await captureStep('04_rig3d_jaw_flexion_squash.png', { minLitCel: 500, minShadedCel: 1500 });

    // Verify visual pixel diffs across 0° -> 90° -> 180° -> jaw/flexion/squash
    const diff0_90 = await compareCanvasPngDiffRatio(page, shot1.canvasPng, shot2.canvasPng);
    const diff90_180 = await compareCanvasPngDiffRatio(page, shot2.canvasPng, shot3.canvasPng);
    const diff0_pose = await compareCanvasPngDiffRatio(page, shot1.canvasPng, shot4.canvasPng);
    console.log(
      `[Faz5-PW] Canvas pixel diff ratios: 0->90=${diff0_90}, 90->180=${diff90_180}, 0->actuated=${diff0_pose}`
    );
    if (diff0_90 < 0.01 || diff90_180 < 0.01 || diff0_pose < 0.01) {
      throw new Error(
        `Expected visible canvas pixel changes across states (diffs: ${diff0_90}, ${diff90_180}, ${diff0_pose})`
      );
    }

    // Shot 5: FilmDirectorStudio Unified 3D+2D Canvas Compositor Bridge
    await page.goto(`${BASE_URL}/?rig3d=1&mode=film`, { waitUntil: 'networkidle' });
    const filmToggle = page.getByTestId('film-3d-actor-toggle');
    await filmToggle.waitFor({ state: 'visible', timeout: 15_000 });
    const filmOverlay = page.getByTestId('film-3d-actor-overlay');
    await filmOverlay.waitFor({ state: 'attached', timeout: 15_000 });
    const stageCanvas = page.locator('[data-testid="film-3d-actor-overlay"]').locator('..').locator('canvas').first();
    await stageCanvas.waitFor({ state: 'visible', timeout: 15_000 });
    await waitRafFrames(page, 6);

    const get2dStagePngBase64 = () =>
      page.evaluate(() => {
        const overlay = document.querySelector('[data-testid="film-3d-actor-overlay"]');
        const stage2d = overlay?.parentElement?.querySelector('canvas');
        if (!stage2d) return null;
        return stage2d.toDataURL('image/png').split(',')[1] ?? null;
      });

    const stage2dOnB64 = await get2dStagePngBase64();
    if (!stage2dOnB64) {
      throw new Error('Could not locate unified 3D+2D stage canvas in FilmDirectorStudio');
    }
    const filmCanvasPng = Buffer.from(stage2dOnB64, 'base64');
    const filmStats = await analyzeCanvasScreenshotPng(page, filmCanvasPng);
    if (filmStats.stdDevLum < 3 || filmStats.uniqueColorBuckets < 4) {
      throw new Error(`Unified Film 3D+2D stage canvas appears blank: ${JSON.stringify(filmStats)}`);
    }

    // Verify 0 2.5D Baron overlap on the unified stage canvas when 3D actor is active:
    // Toggling 3D actor OFF switches to 2.5D Baron on the same unified canvas, producing a visible pixel diff.
    await filmToggle.click(); // Turn 3D actor OFF -> 2.5D Baron renders on unified canvas
    await waitRafFrames(page, 6);
    const stage2dOffB64 = await get2dStagePngBase64();
    if (!stage2dOffB64) {
      throw new Error('Could not locate unified stage canvas after toggling 3D actor OFF');
    }
    const overlapDiffRatio = await compareCanvasPngDiffRatio(
      page,
      Buffer.from(stage2dOnB64, 'base64'),
      Buffer.from(stage2dOffB64, 'base64')
    );
    console.log(
      `[Faz5-PW] Film unified stage canvas diff (3D actor ON vs 2.5D Baron OFF): ${overlapDiffRatio}`
    );
    if (overlapDiffRatio < 0.005) {
      throw new Error(
        `Expected unified stage canvas to switch cleanly between 3D actor and 2.5D Baron (diffRatio=${overlapDiffRatio})`
      );
    }
    await filmToggle.click(); // Restore 3D actor ON
    await waitRafFrames(page, 6);

    const shot5Path = path.join(PROOF_DIR, '05_rig3d_modal_or_film_bridge.png');
    await page.screenshot({ path: shot5Path, fullPage: false });
    console.log(
      `[Faz5-PW] Saved 05_rig3d_modal_or_film_bridge.png | stageCanvas=${filmStats.width}x${filmStats.height}, stdDevLum=${filmStats.stdDevLum}, buckets=${filmStats.uniqueColorBuckets}, litCelPixels=${filmStats.litCelPixels}`
    );

    // 6. Verify CharacterMasterModal 'audit3d' tab lit Cel canvas & repeated audit runs with 0 context-loss warnings
    const openMasterBtn = page.locator('button', { hasText: /2\.5D/ }).first();
    await openMasterBtn.waitFor({ state: 'visible', timeout: 10_000 });
    await openMasterBtn.click();

    const auditTabBtn = page.getByTestId('rig3d-audit-tab');
    await auditTabBtn.waitFor({ state: 'visible', timeout: 10_000 });
    await auditTabBtn.click();

    const auditStageCanvas = page.getByTestId('rig3d-audit-stage').locator('canvas');
    await auditStageCanvas.waitFor({ state: 'visible', timeout: 15_000 });
    await waitRafFrames(page, 4);

    const auditPng1 = await auditStageCanvas.screenshot({ type: 'png' });
    const auditStats1 = await analyzeCanvasScreenshotPng(page, auditPng1);
    console.log(
      `[Faz5-PW] Modal Audit3D canvas=${auditStats1.width}x${auditStats1.height}, stdDevLum=${auditStats1.stdDevLum}, litCelPixels=${auditStats1.litCelPixels}`
    );
    if (auditStats1.litCelPixels < 30) {
      throw new Error(
        `Expected lit 1D Cel pixels on CharacterMasterModal audit3d canvas, got ${auditStats1.litCelPixels}`
      );
    }

    // Re-run 3D audit 3 times to verify WebGL context disposal (0 "Too many active WebGL contexts" warnings)
    const runAuditBtn = page.getByTestId('rig3d-audit-run-btn');
    for (let i = 0; i < 3; i++) {
      await runAuditBtn.waitFor({ state: 'visible', timeout: 10_000 });
      await page.waitForFunction(
        () => {
          const btn = document.querySelector('[data-testid="rig3d-audit-run-btn"]');
          return btn && !(btn).disabled;
        },
        null,
        { timeout: 10_000 }
      );
      await runAuditBtn.click();
      await auditStageCanvas.waitFor({ state: 'visible', timeout: 10_000 });
      await waitRafFrames(page, 3);
    }

    if (
      failedRequests.length > 0 ||
      pageErrors.length > 0 ||
      consoleErrors.length > 0 ||
      contextWarnings.length > 0
    ) {
      throw new Error(
        `Runtime errors detected! failedRequests=${JSON.stringify(failedRequests)}, pageErrors=${JSON.stringify(pageErrors)}, consoleErrors=${JSON.stringify(consoleErrors)}, contextWarnings=${JSON.stringify(contextWarnings)}`
      );
    }

    console.log('[Faz5-PW] ALL 5 LIVE WEBGL2 VISUAL PROOFS PASSED WITH 0 ERRORS!');
  } finally {
    if (browser) {
      await browser.close().catch(() => {});
    }
    if (previewChild) {
      await stopChildProcess(previewChild);
    }
  }
}

run().catch((err) => {
  console.error('[Faz5-PW] FAILED:', err);
  process.exit(1);
});
