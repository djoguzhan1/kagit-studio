import { spawn, type ChildProcess } from 'node:child_process';
import * as http from 'node:http';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { chromium, type Browser, type Page } from 'playwright';

const SCREENSHOT_DIR = path.resolve('artifacts', 'screenshots');
const PROOF_DIR = process.env.PROOF_DIR ? path.resolve(process.env.PROOF_DIR) : path.resolve('artifacts', 'proof');
const DEFAULT_HOST = '127.0.0.1';
const PREVIEW_PORT = 4173;
const DEV_PORT = 8034;

interface TestResult {
  step: string;
  scenario: 'sample_baron' | 'custom_drawing';
  stage: 'InstantAliveStage' | 'PuppetStudio_Flex' | 'PuppetStudio_Cutout' | 'FilmDirectorStudio';
  passed: boolean;
  screenshotPath: string;
  webglErrors: string[];
  consoleErrors: string[];
  metrics: Record<string, unknown>;
}

const results: TestResult[] = [];

function ensureDir(dir: string): void {
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
}

async function isPortReachable(port: number, host = DEFAULT_HOST): Promise<boolean> {
  return new Promise((resolve) => {
    const req = http.request({ host, port, path: '/', method: 'GET', timeout: 1500 }, (res) => {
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

async function startServerIfNeeded(): Promise<{ serverProcess: ChildProcess | null; url: string }> {
  // Check if preview port (4173) is already running
  if (await isPortReachable(PREVIEW_PORT)) {
    console.log(`[Playwright] Preview server detected at http://${DEFAULT_HOST}:${PREVIEW_PORT}`);
    return { serverProcess: null, url: `http://${DEFAULT_HOST}:${PREVIEW_PORT}` };
  }

  // Check if dev port (8034) is already running
  if (await isPortReachable(DEV_PORT)) {
    console.log(`[Playwright] Dev server detected at http://${DEFAULT_HOST}:${DEV_PORT}`);
    return { serverProcess: null, url: `http://${DEFAULT_HOST}:${DEV_PORT}` };
  }

  console.log(`[Playwright] Launching preview server on http://${DEFAULT_HOST}:${PREVIEW_PORT}...`);
  const isWindows = process.platform === 'win32';
  const npmCmd = isWindows ? 'npx.cmd' : 'npx';
  const child = spawn(npmCmd, ['vite', 'preview', '--port', String(PREVIEW_PORT), '--host', DEFAULT_HOST], {
    stdio: 'pipe',
    shell: true,
  });

  child.stdout?.on('data', (d) => process.stdout.write(`[Server] ${d}`));
  child.stderr?.on('data', (d) => process.stderr.write(`[Server ERR] ${d}`));

  const maxWaitMs = 15000;
  const start = Date.now();
  while (Date.now() - start < maxWaitMs) {
    if (await isPortReachable(PREVIEW_PORT)) {
      console.log(`[Playwright] Server is ready on http://${DEFAULT_HOST}:${PREVIEW_PORT}`);
      return { serverProcess: child, url: `http://${DEFAULT_HOST}:${PREVIEW_PORT}` };
    }
    await new Promise((r) => setTimeout(r, 400));
  }

  throw new Error(`Failed to reach preview server on port ${PREVIEW_PORT} within ${maxWaitMs}ms`);
}

async function launchChromium(): Promise<Browser> {
  const launchOptions = {
    headless: true,
    args: [
      '--use-gl=angle',
      '--use-angle=default',
      '--enable-webgl',
      '--enable-webgl2-compute-context',
      '--ignore-gpu-blocklist',
      '--no-sandbox',
      '--disable-setuid-sandbox',
    ],
  };

  try {
    return await chromium.launch({ ...launchOptions, channel: 'chrome' });
  } catch {
    try {
      return await chromium.launch({ ...launchOptions, channel: 'msedge' });
    } catch {
      return await chromium.launch(launchOptions);
    }
  }
}

async function attachWebGLSpy(page: Page, errorLog: string[]): Promise<void> {
  await page.evaluate(() => {
    const origDrawElements = WebGL2RenderingContext.prototype.drawElements;
    const origDrawArrays = WebGL2RenderingContext.prototype.drawArrays;

    (window as unknown as { __webglErrors: string[] }).__webglErrors = [];

    WebGL2RenderingContext.prototype.drawElements = function (...args) {
      const errBefore = this.getError();
      if (errBefore !== 0) {
        (window as unknown as { __webglErrors: string[] }).__webglErrors.push(
          `Pre-drawElements error: ${errBefore}`
        );
      }
      const res = origDrawElements.apply(this, args);
      const errAfter = this.getError();
      if (errAfter !== 0) {
        (window as unknown as { __webglErrors: string[] }).__webglErrors.push(
          `Post-drawElements error: ${errAfter}`
        );
      }
      return res;
    };

    WebGL2RenderingContext.prototype.drawArrays = function (...args) {
      const errBefore = this.getError();
      if (errBefore !== 0) {
        (window as unknown as { __webglErrors: string[] }).__webglErrors.push(
          `Pre-drawArrays error: ${errBefore}`
        );
      }
      const res = origDrawArrays.apply(this, args);
      const errAfter = this.getError();
      if (errAfter !== 0) {
        (window as unknown as { __webglErrors: string[] }).__webglErrors.push(
          `Post-drawArrays error: ${errAfter}`
        );
      }
      return res;
    };
  });
}

async function collectPageWebGLState(page: Page): Promise<{
  webglErrors: string[];
  darkBodyPixels: number;
  canvasCount: number;
}> {
  return await page.evaluate(() => {
    const errs = (window as unknown as { __webglErrors: string[] }).__webglErrors || [];

    // Find main canvas on page and sample dark pixels in the central character region
    const canvases = Array.from(document.querySelectorAll('canvas'));
    let maxDarkPixels = 0;

    for (const c of canvases) {
      try {
        const w = c.width;
        const h = c.height;
        if (w < 100 || h < 100) continue;

        // Try WebGL2 readPixels or 2D getImageData
        const gl = c.getContext('webgl2') as WebGL2RenderingContext | null;
        if (gl) {
          const pixels = new Uint8Array(w * h * 4);
          gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
          let dark = 0;
          for (let i = 0; i < pixels.length; i += 4) {
            const a = pixels[i + 3];
            const r = pixels[i];
            const g = pixels[i + 1];
            const b = pixels[i + 2];
            // Dark character pixel (high alpha, low brightness)
            if (a > 50 && (r + g + b) / 3 < 180) dark++;
          }
          if (dark > maxDarkPixels) maxDarkPixels = dark;
        } else {
          const ctx2d = c.getContext('2d');
          if (ctx2d) {
            const img = ctx2d.getImageData(0, 0, w, h);
            let dark = 0;
            for (let i = 0; i < img.data.length; i += 4) {
              const a = img.data[i + 3];
              const r = img.data[i];
              const g = img.data[i + 1];
              const b = img.data[i + 2];
              if (a > 50 && (r + g + b) / 3 < 180) dark++;
            }
            if (dark > maxDarkPixels) maxDarkPixels = dark;
          }
        }
      } catch {
        // Continue inspecting other canvases
      }
    }

    return {
      webglErrors: [...errs],
      darkBodyPixels: maxDarkPixels,
      canvasCount: canvases.length,
    };
  });
}

interface MiniFilmAlignmentMetrics {
  foundCanvas: boolean;
  canvasW: number;
  canvasH: number;
  heroInkPixels: number;
  topLeftInkPixels: number;
  actorCenterXNorm: number;
  shadowCenterXNorm: number;
  horizontalOffsetNorm: number;
  actorVerticalSpanNorm: number;
  heroMaxYNorm: number;
  aligned: boolean;
}

async function inspectMiniFilmActorShadowAlignment(page: Page): Promise<MiniFilmAlignmentMetrics> {
  return await page.evaluate(() => {
    const canvases = Array.from(document.querySelectorAll('canvas'));
    let stageCanvas: HTMLCanvasElement | null = null;
    let bestArea = 0;
    for (const c of canvases) {
      if (c.width >= 600 && c.height >= 300) {
        const area = c.width * c.height;
        if (area > bestArea) {
          bestArea = area;
          stageCanvas = c;
        }
      }
    }
    if (!stageCanvas) {
      return {
        foundCanvas: false,
        canvasW: 0,
        canvasH: 0,
        heroInkPixels: 0,
        topLeftInkPixels: 0,
        actorCenterXNorm: 0,
        shadowCenterXNorm: 0,
        horizontalOffsetNorm: 1,
        actorVerticalSpanNorm: 0,
        heroMaxYNorm: 0,
        aligned: false,
      };
    }

    const w = stageCanvas.width;
    const h = stageCanvas.height;
    const ctx2d = stageCanvas.getContext('2d');
    let data: Uint8ClampedArray | Uint8Array | null = null;
    let flipY = false;
    if (ctx2d) {
      data = ctx2d.getImageData(0, 0, w, h).data;
    } else {
      const gl = stageCanvas.getContext('webgl2') as WebGL2RenderingContext | null;
      if (gl) {
        const buf = new Uint8Array(w * h * 4);
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
        data = buf;
        flipY = true;
      }
    }
    if (!data) {
      return {
        foundCanvas: true,
        canvasW: w,
        canvasH: h,
        heroInkPixels: 0,
        topLeftInkPixels: 0,
        actorCenterXNorm: 0,
        shadowCenterXNorm: 0,
        horizontalOffsetNorm: 1,
        actorVerticalSpanNorm: 0,
        heroMaxYNorm: 0,
        aligned: false,
      };
    }

    let heroInkPixels = 0;
    let heroSumX = 0;
    let heroMinY = h;
    let heroMaxY = 0;
    let topLeftInkPixels = 0;
    let shadowPixels = 0;
    let shadowSumX = 0;

    const heroX0 = Math.floor(w * 0.22);
    const heroX1 = Math.ceil(w * 0.78);
    const heroY0 = Math.floor(h * 0.18);
    const heroY1 = Math.ceil(h * 0.78);

    const tlX0 = Math.floor(w * 0.02);
    const tlX1 = Math.ceil(w * 0.22);
    const tlY0 = Math.floor(h * 0.02);
    const tlY1 = Math.ceil(h * 0.35);

    const shX0 = Math.floor(w * 0.22);
    const shX1 = Math.ceil(w * 0.78);
    const shY0 = Math.floor(h * 0.68);
    const shY1 = Math.ceil(h * 0.88);

    for (let y = 0; y < h; y++) {
      const sy = flipY ? h - 1 - y : y;
      for (let x = 0; x < w; x++) {
        const idx = (sy * w + x) * 4;
        const r = data[idx];
        const g = data[idx + 1];
        const b = data[idx + 2];
        const a = data[idx + 3];
        if (a < 100) continue;
        const lum = (r + g + b) / 3;

        if (x >= heroX0 && x <= heroX1 && y >= heroY0 && y <= heroY1 && lum < 95) {
          heroInkPixels++;
          heroSumX += x;
          if (y < heroMinY) heroMinY = y;
          if (y > heroMaxY) heroMaxY = y;
        }
        if (x >= tlX0 && x <= tlX1 && y >= tlY0 && y <= tlY1 && lum < 95) {
          topLeftInkPixels++;
        }
        if (x >= shX0 && x <= shX1 && y >= shY0 && y <= shY1 && lum < 135) {
          shadowPixels++;
          shadowSumX += x;
        }
      }
    }

    const actorCenterXNorm = heroInkPixels > 0 ? heroSumX / heroInkPixels / w : 0;
    const shadowCenterXNorm = shadowPixels > 0 ? shadowSumX / shadowPixels / w : 0;
    const horizontalOffsetNorm = Math.abs(actorCenterXNorm - shadowCenterXNorm);
    const actorVerticalSpanNorm = heroInkPixels > 0 && heroMaxY > heroMinY ? (heroMaxY - heroMinY) / h : 0;
    const heroMaxYNorm = heroInkPixels > 0 ? heroMaxY / h : 0;

    const aligned =
      heroInkPixels >= 1500 &&
      heroInkPixels > topLeftInkPixels * 1.5 &&
      shadowPixels >= 100 &&
      horizontalOffsetNorm <= 0.12 &&
      actorVerticalSpanNorm >= 0.20 &&
      heroMaxYNorm >= 0.55;

    return {
      foundCanvas: true,
      canvasW: w,
      canvasH: h,
      heroInkPixels,
      topLeftInkPixels,
      actorCenterXNorm: Number(actorCenterXNorm.toFixed(4)),
      shadowCenterXNorm: Number(shadowCenterXNorm.toFixed(4)),
      horizontalOffsetNorm: Number(horizontalOffsetNorm.toFixed(4)),
      actorVerticalSpanNorm: Number(actorVerticalSpanNorm.toFixed(4)),
      heroMaxYNorm: Number(heroMaxYNorm.toFixed(4)),
      aligned,
    };
  });
}

async function takeProofScreenshot(
  page: Page,
  proofFilename: string,
  legacyFilename?: string
): Promise<string> {
  ensureDir(PROOF_DIR);
  ensureDir(SCREENSHOT_DIR);
  const proofPath = path.join(PROOF_DIR, proofFilename);
  await page.screenshot({ path: proofPath, fullPage: true });
  const mirrorPath = path.join(SCREENSHOT_DIR, proofFilename);
  if (mirrorPath !== proofPath) {
    try {
      fs.copyFileSync(proofPath, mirrorPath);
    } catch {
      // ignore mirror error
    }
  }
  if (legacyFilename) {
    const legacyPath = path.join(SCREENSHOT_DIR, legacyFilename);
    try {
      fs.copyFileSync(proofPath, legacyPath);
    } catch {
      // ignore mirror error
    }
  }
  return proofPath;
}

export async function runVisualVerification(): Promise<TestResult[]> {
  ensureDir(SCREENSHOT_DIR);
  ensureDir(PROOF_DIR);
  console.log('[Playwright] Starting full visual verification...');

  const { serverProcess, url } = await startServerIfNeeded();
  const browser = await launchChromium();
  const context = await browser.newContext({
    viewport: { width: 1280, height: 800 },
    deviceScaleFactor: 1,
  });

  const page = await context.newPage();

  const consoleErrors: string[] = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      const txt = msg.text();
      consoleErrors.push(txt);
      console.error(`[Browser Console Error] ${txt}`);
    }
  });

  try {
    // -------------------------------------------------------------------------
    // SCENARIO 1: ÖRNEK ÇİZİM ("ŞAPKALI BARON")
    // -------------------------------------------------------------------------
    console.log('\n=== SCENARIO 1: Örnek Çizim ("Şapkalı Baron") ===');
    await page.goto(url, { waitUntil: 'networkidle' });
    await attachWebGLSpy(page, []);

    // Step 1: CANLANDIR (InstantAliveStage)
    console.log('[Step 1.1] Triggering CANLANDIR on sample hero mascot...');
    // Click CANLANDIR (or Quick Sample)
    const canlandirBtn = page.locator('button:has-text("CANLANDIR"), [data-tour="desk-alive-actions"] button').first();
    await canlandirBtn.waitFor({ state: 'visible', timeout: 8000 });
    await canlandirBtn.click();

    // Wait for character intake & stage transition to living playback
    await page.waitForTimeout(2500);

    const shot1 = path.join(SCREENSHOT_DIR, '01_baron_instant_alive.png');
    await page.screenshot({ path: shot1, fullPage: true });

    let state = await collectPageWebGLState(page);
    results.push({
      step: '1.1 Baron InstantAliveStage Initial',
      scenario: 'sample_baron',
      stage: 'InstantAliveStage',
      passed: state.webglErrors.length === 0,
      screenshotPath: shot1,
      webglErrors: [...state.webglErrors],
      consoleErrors: [...consoleErrors],
      metrics: { darkBodyPixels: state.darkBodyPixels, canvasCount: state.canvasCount },
    });

    // Step 1.2: Zıpla & Dans Control
    console.log('[Step 1.2] Testing "Zıpla & Dans" toy mode...');
    const danceBtn = page.locator('button:has-text("Zıpla & Dans"), button:has-text("Dance")').first();
    if (await danceBtn.isVisible()) {
      await danceBtn.click();
      await page.waitForTimeout(1800);
    }
    const shot2 = path.join(SCREENSHOT_DIR, '02_baron_instant_alive_dance.png');
    await page.screenshot({ path: shot2, fullPage: true });
    state = await collectPageWebGLState(page);
    results.push({
      step: '1.2 Baron Zıpla & Dans Mode',
      scenario: 'sample_baron',
      stage: 'InstantAliveStage',
      passed: state.webglErrors.length === 0,
      screenshotPath: shot2,
      webglErrors: [...state.webglErrors],
      consoleErrors: [...consoleErrors],
      metrics: { darkBodyPixels: state.darkBodyPixels },
    });

    // Step 1.3: Konuş Control
    console.log('[Step 1.3] Testing "Konuş" toy mode...');
    const talkBtn = page.locator('button:has-text("Konuş"), button:has-text("Talk")').first();
    if (await talkBtn.isVisible()) {
      await talkBtn.click();
      await page.waitForTimeout(1800);
    }
    const shot3 = path.join(SCREENSHOT_DIR, '03_baron_instant_alive_talk.png');
    await page.screenshot({ path: shot3, fullPage: true });
    state = await collectPageWebGLState(page);
    results.push({
      step: '1.3 Baron Konuş Mode',
      scenario: 'sample_baron',
      stage: 'InstantAliveStage',
      passed: state.webglErrors.length === 0,
      screenshotPath: shot3,
      webglErrors: [...state.webglErrors],
      consoleErrors: [...consoleErrors],
      metrics: { darkBodyPixels: state.darkBodyPixels },
    });

    // Step 2: Puppet Studio (Kukla)
    console.log('[Step 2.1] Navigating to Puppet Studio (Kukla - Esnek Kukla)...');
    // First, enter studio from InstantAliveStage if "Stüdyoda Düzenle" is visible
    const editInStudioBtn = page.locator('button:has-text("Stüdyoda Düzenle"), button:has-text("Edit in Studio")').first();
    if (await editInStudioBtn.isVisible()) {
      console.log('[Step 2] Entering Studio via "Stüdyoda Düzenle"...');
      await editInStudioBtn.click();
      await page.waitForTimeout(3000);
    }

    // Now click Puppet Studio in top nav
    const puppetNavBtn = page.locator('nav button[title*="Kukla"], nav button[aria-label*="Kukla"], nav button:has-text("Kukla"), div:has-text("Canlı Kukla")').first();
    if (await puppetNavBtn.isVisible()) {
      await puppetNavBtn.click();
      await page.waitForTimeout(2500);
    }

    // Esnek Kukla (Hızlı)
    const flexTab = page.locator('button:has-text("Esnek Kukla")').first();
    if (await flexTab.isVisible()) {
      await flexTab.click();
      await page.waitForTimeout(2000);
    }
    const shot4 = await takeProofScreenshot(page, '04_baron_kukla_esnek.png', '04_baron_puppet_flex.png');
    state = await collectPageWebGLState(page);
    results.push({
      step: '2.1 Baron Esnek Kukla (Hızlı)',
      scenario: 'sample_baron',
      stage: 'PuppetStudio_Flex',
      passed: state.webglErrors.length === 0,
      screenshotPath: shot4,
      webglErrors: [...state.webglErrors],
      consoleErrors: [...consoleErrors],
      metrics: { darkBodyPixels: state.darkBodyPixels },
    });

    // Eklemli Kukla (Parçalı)
    console.log('[Step 2.2] Switching to Eklemli Kukla (Parçalı)...');
    const cutoutTab = page.locator('button:has-text("Eklemli Kukla")').first();
    if (await cutoutTab.isVisible()) {
      await cutoutTab.click();
      await page.waitForTimeout(2000);
    }

    // If empty state card is displayed, start from sample or art
    const trySampleBtn = page.locator('button:has-text("Hazır Karakterle Başla"), button:has-text("Start with Sample Hero")').first();
    const fromArtBtn = page.locator('button:has-text("Çizimimden Al"), button:has-text("Use My Drawing")').first();
    if (await trySampleBtn.isVisible()) {
      console.log('[Step 2.2] Clicking "Hazır Karakterle Başla" on cutout empty card...');
      await trySampleBtn.click();
      await page.waitForTimeout(2500);
    } else if (await fromArtBtn.isVisible()) {
      console.log('[Step 2.2] Clicking "Çizimimden Al" on cutout empty card...');
      await fromArtBtn.click();
      await page.waitForTimeout(2500);
    }

    // Auto-split parts if needed
    const autoSplitBtn = page.locator('button:has-text("Otomatik"), button:has-text("Auto Split")').first();
    if (await autoSplitBtn.isVisible()) {
      console.log('[Step 2.2] Triggering Otomatik Parçala...');
      await autoSplitBtn.click();
      await page.waitForTimeout(3500);
    }

    // Switch to animate sub-mode if available ("2. Sahnede Oynat")
    const animModeBtn = page.locator('button:has-text("2. Sahnede Oynat"), button:has-text("Sahnede Oynat"), button:has-text("Animate")').first();
    if (await animModeBtn.isVisible()) {
      await animModeBtn.click();
      await page.waitForTimeout(1500);
    }

    // Select articulated limb
    const limbItem = page.locator('div:has-text("Kol"), div:has-text("Arm"), div:has-text("Bacak"), div:has-text("Leg")').first();
    if (await limbItem.isVisible()) {
      console.log('[Step 2.2] Selecting articulated limb...');
      await limbItem.click();
      await page.waitForTimeout(1000);
    }

    // Actuate rotation slider to +60° (Contract 3.3 proof)
    console.log('[Step 2.2] Actuating limb rotation slider to +60°...');
    await page.evaluate(() => {
      const slider = document.querySelector('input[type="range"][min="-150"]') as HTMLInputElement;
      if (slider) {
        const nativeSetter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value')?.set;
        if (nativeSetter) {
          nativeSetter.call(slider, '60');
        } else {
          slider.value = '60';
        }
        slider.dispatchEvent(new Event('input', { bubbles: true }));
        slider.dispatchEvent(new Event('change', { bubbles: true }));
      }
    });
    await page.waitForTimeout(2000);

    const shot5 = await takeProofScreenshot(page, '01_baron_kukla_parcali_bent.png', '05_baron_puppet_cutout.png');
    state = await collectPageWebGLState(page);
    results.push({
      step: '2.2 Baron Eklemli Kukla (Parçalı) Bent +60°',
      scenario: 'sample_baron',
      stage: 'PuppetStudio_Cutout',
      passed: state.webglErrors.length === 0,
      screenshotPath: shot5,
      webglErrors: [...state.webglErrors],
      consoleErrors: [...consoleErrors],
      metrics: { darkBodyPixels: state.darkBodyPixels },
    });

    // Step 3: Mini Film (FilmDirectorStudio)
    console.log('[Step 3.1] Navigating to Mini Film (FilmDirectorStudio)...');
    const filmNavBtn = page.locator('nav button[title*="Film"], nav button[aria-label*="Film"], nav button:has-text("Film"), button:has-text("Film Sahnesi")').first();
    if (await filmNavBtn.isVisible()) {
      await filmNavBtn.click();
      await page.waitForTimeout(2500);
    }

    // Select Story Preset: Gün Batımı Tepesi & Rüzgâr (Contract 2 proof scene for Baron)
    const sunsetStoryBtn1 = page.locator('button:has-text("Gün Batımı Tepesi"), button:has-text("Golden Sunset")').first();
    if (await sunsetStoryBtn1.isVisible()) {
      console.log('[Step 3.1] Selecting story preset "Gün Batımı Tepesi & Rüzgâr" for Baron...');
      await sunsetStoryBtn1.click();
      await page.waitForTimeout(3000);
    }

    // Select Plan 1 (Koş)
    const plan1Card = page.locator('div.group.shrink-0.w-52').first();
    if (await plan1Card.isVisible()) {
      await plan1Card.click();
      await page.waitForTimeout(1500);
    }

    const playFilmBtn = page.locator('button[data-tour="film-play"], button:has-text("Oynat"), button:has-text("Play")').first();
    if (await playFilmBtn.isVisible()) {
      await playFilmBtn.click();
      await page.waitForTimeout(2000);
    }
    const shot6 = await takeProofScreenshot(page, '02_baron_minifilm_25d.png', '06_baron_mini_film_25d.png');
    state = await collectPageWebGLState(page);
    const baronAlign = await inspectMiniFilmActorShadowAlignment(page);
    console.log('[Step 3.1] Mini Film alignment:', baronAlign);
    results.push({
      step: '3.1 Baron Mini Film 2.5D Playback',
      scenario: 'sample_baron',
      stage: 'FilmDirectorStudio',
      passed: state.webglErrors.length === 0 && baronAlign.aligned,
      screenshotPath: shot6,
      webglErrors: [...state.webglErrors],
      consoleErrors: [...consoleErrors],
      metrics: { darkBodyPixels: state.darkBodyPixels, miniFilmAlignment: baronAlign },
    });

    // -------------------------------------------------------------------------
    // SCENARIO 2: SIFIRDAN KENDİ ÇİZİMİ (USER SCRATCH DRAWING)
    // -------------------------------------------------------------------------
    console.log('\n=== SCENARIO 2: Sıfırdan Kendi Çizimi (Canvas Stroke Drawing) ===');
    // Return to desk
    const backToDeskBtn = page.locator('button[title*="Masa"], button[aria-label*="Masa"], button:has-text("Atölye")').first();
    if (await backToDeskBtn.isVisible()) {
      await backToDeskBtn.click();
      await page.waitForTimeout(1000);
    } else {
      await page.goto(url, { waitUntil: 'networkidle' });
      await page.waitForTimeout(1000);
    }

    // If currently in alive phase on InstantAliveStage, return to draw phase
    const redrawBtn = page.locator('button:has-text("Çizimi Değiştir"), button:has-text("Redraw")').first();
    if (await redrawBtn.isVisible()) {
      console.log('[Step 4.1] Switching back to draw mode via "Çizimi Değiştir"...');
      await redrawBtn.click();
      await page.waitForTimeout(1000);
    }

    // Clear canvas so Baron underlay is removed
    const clearBtn = page.locator('button[title*="Temizle"], button[aria-label*="Temizle"], button[title*="Clear"]').first();
    if (await clearBtn.isVisible()) {
      console.log('[Step 4.1] Clearing canvas with Temizle...');
      await clearBtn.click();
      await page.waitForTimeout(800);
    }

    // Locate drawing canvas
    const drawCanvas = page.locator('canvas').first();
    if (await drawCanvas.isVisible()) {
      const box = await drawCanvas.boundingBox();
      if (box) {
        console.log(`[Step 4.1] Drawing custom character strokes on canvas at (${box.x}, ${box.y}, ${box.width}x${box.height})...`);
        const cx = box.x + box.width * 0.5;
        const cy = box.y + box.height * 0.5;

        // Draw head circle
        await page.mouse.move(cx, cy - 80);
        await page.mouse.down();
        for (let a = 0; a <= Math.PI * 2; a += 0.4) {
          await page.mouse.move(cx + Math.cos(a) * 35, cy - 80 + Math.sin(a) * 35);
        }
        await page.mouse.up();

        // Draw torso
        await page.mouse.move(cx, cy - 40);
        await page.mouse.down();
        await page.mouse.move(cx, cy + 40);
        await page.mouse.up();

        // Draw left arm
        await page.mouse.move(cx, cy - 20);
        await page.mouse.down();
        await page.mouse.move(cx - 50, cy + 10);
        await page.mouse.up();

        // Draw right arm
        await page.mouse.move(cx, cy - 20);
        await page.mouse.down();
        await page.mouse.move(cx + 50, cy + 10);
        await page.mouse.up();

        // Draw left leg
        await page.mouse.move(cx, cy + 40);
        await page.mouse.down();
        await page.mouse.move(cx - 30, cy + 100);
        await page.mouse.up();

        // Draw right leg
        await page.mouse.move(cx, cy + 40);
        await page.mouse.down();
        await page.mouse.move(cx + 30, cy + 100);
        await page.mouse.up();
      }
    }

    // Trigger CANLANDIR on custom drawing
    const customAnimateBtn = page.locator('button:has-text("CANLANDIR"), button:has-text("Canlandır")').first();
    if (await customAnimateBtn.isVisible()) {
      await customAnimateBtn.click();
      await page.waitForTimeout(3000);
    }

    const shot7 = path.join(SCREENSHOT_DIR, '07_custom_drawing_instant_alive.png');
    await page.screenshot({ path: shot7, fullPage: true });
    state = await collectPageWebGLState(page);
    results.push({
      step: '4.1 Custom Drawing InstantAliveStage',
      scenario: 'custom_drawing',
      stage: 'InstantAliveStage',
      passed: state.webglErrors.length === 0,
      screenshotPath: shot7,
      webglErrors: [...state.webglErrors],
      consoleErrors: [...consoleErrors],
      metrics: { darkBodyPixels: state.darkBodyPixels },
    });

    // Custom Puppet
    const customEditInStudioBtn = page.locator('button:has-text("Stüdyoda Düzenle"), button:has-text("Edit in Studio")').first();
    if (await customEditInStudioBtn.isVisible()) {
      console.log('[Step 4.2] Transferring drawing to Studio via "Stüdyoda Düzenle"...');
      await customEditInStudioBtn.click();
      await page.waitForTimeout(3000);
    }
    const puppetNav2 = page.locator('nav button[title*="Kukla"], nav button[aria-label*="Kukla"], nav button:has-text("Kukla"), div:has-text("Canlı Kukla")').first();
    if (await puppetNav2.isVisible()) {
      await puppetNav2.click();
      await page.waitForTimeout(2500);
    }

    // In Puppet Studio: if empty flex card is showing, load from art
    const flexFromArtBtn = page.locator('button:has-text("Çizimimden Al"), button:has-text("Use My Drawing")').first();
    if (await flexFromArtBtn.isVisible()) {
      console.log('[Step 4.2] Clicking "Çizimimden Al" in PuppetStudio flex mode...');
      await flexFromArtBtn.click();
      await page.waitForTimeout(3500);
    }
    const flexArtSideBtn = page.locator('button:has-text("Çizimim")').first();
    if (await flexArtSideBtn.isVisible()) {
      await flexArtSideBtn.click();
      await page.waitForTimeout(2000);
    }
    await page.waitForTimeout(2000);

    const shot8 = await takeProofScreenshot(page, '05_custom_kukla_esnek.png', '08_custom_drawing_puppet_flex.png');
    state = await collectPageWebGLState(page);
    results.push({
      step: '4.2 Custom Drawing Puppet Flex',
      scenario: 'custom_drawing',
      stage: 'PuppetStudio_Flex',
      passed: state.webglErrors.length === 0,
      screenshotPath: shot8,
      webglErrors: [...state.webglErrors],
      consoleErrors: [...consoleErrors],
      metrics: { darkBodyPixels: state.darkBodyPixels },
    });

    // Custom Film
    console.log('[Step 4.3] Navigating to Mini Film for Custom Stick Figure...');
    const filmNav2 = page.locator('nav button[title*="Film"], nav button[aria-label*="Film"], nav button:has-text("Film"), button:has-text("Film Sahnesi")').first();
    if (await filmNav2.isVisible()) {
      await filmNav2.click();
      await page.waitForTimeout(2500);
    }

    // Open Tab 2 (Oyuncu & Dekor) to switch actor to Custom Drawing
    const castTabBtn = page.locator('button:has-text("Oyuncu & Dekor"), button:has-text("Cast & Set"), button:has-text("Oyuncu")').first();
    if (await castTabBtn.isVisible()) {
      console.log('[Step 4.3] Opening Oyuncu & Dekor tab...');
      await castTabBtn.click();
      await page.waitForTimeout(1500);
    }

    // Click "Çizimim" (handleUseActiveDrawingAsActor)
    const filmUseArtBtn = page.locator('button:has-text("Çizimim"), button:has-text("My Art")').first();
    if (await filmUseArtBtn.isVisible()) {
      console.log('[Step 4.3] Selecting "Çizimim" as film actor...');
      await filmUseArtBtn.click();
      await page.waitForTimeout(3000);
    }

    // Switch back to Tab 1 (Hikâye)
    const storyTabBtn = page.locator('button:has-text("Hikâye"), button:has-text("Story")').first();
    if (await storyTabBtn.isVisible()) {
      console.log('[Step 4.3] Switching back to Hikâye tab...');
      await storyTabBtn.click();
      await page.waitForTimeout(1500);
    }

    // Select Story Preset: Gün Batımı Tepesi & Rüzgâr (which contains Plan 2 · Sevinçle Zıpla)
    const sunsetStoryBtn = page.locator('button:has-text("Gün Batımı Tepesi"), button:has-text("Golden Sunset")').first();
    if (await sunsetStoryBtn.isVisible()) {
      console.log('[Step 4.3] Loading story preset "Gün Batımı Tepesi & Rüzgâr"...');
      await sunsetStoryBtn.click();
      await page.waitForTimeout(3500);
    }

    // Select Plan 2 (Sevinçle Zıpla) from timeline cards
    console.log('[Step 4.3] Selecting Plan 2 (Orta · 2.5s · Sevinçle Zıpla)...');
    const plan2TimelineCard = page.locator('div.group.shrink-0.w-52').nth(1);
    if (await plan2TimelineCard.isVisible()) {
      await plan2TimelineCard.click();
      await page.waitForTimeout(2500);
    } else {
      const plan2Fallback = page.locator('div:has-text("Plan 2"), div:has-text("Shot 2")').first();
      if (await plan2Fallback.isVisible()) {
        await plan2Fallback.click();
        await page.waitForTimeout(2500);
      }
    }

    const shot9 = await takeProofScreenshot(page, '03_custom_minifilm_25d.png', '09_custom_drawing_mini_film.png');
    state = await collectPageWebGLState(page);
    const customAlign = await inspectMiniFilmActorShadowAlignment(page);
    console.log('[Step 4.3] Mini Film alignment:', customAlign);
    results.push({
      step: '4.3 Custom Drawing Mini Film 2.5D (Plan 2)',
      scenario: 'custom_drawing',
      stage: 'FilmDirectorStudio',
      passed: state.webglErrors.length === 0 && customAlign.aligned,
      screenshotPath: shot9,
      webglErrors: [...state.webglErrors],
      consoleErrors: [...consoleErrors],
      metrics: { darkBodyPixels: state.darkBodyPixels, miniFilmAlignment: customAlign },
    });

  } finally {
    await browser.close();
    if (serverProcess) {
      serverProcess.kill();
    }
  }

  // Save report
  const reportPath = path.resolve(SCREENSHOT_DIR, 'visual_verification_report.json');
  fs.writeFileSync(reportPath, JSON.stringify(results, null, 2), 'utf-8');
  console.log(`\n[Playwright] Visual verification complete. Report saved to: ${reportPath}`);

  return results;
}

// Direct CLI entrypoint
if (process.argv[1] && process.argv[1].includes('verify-visual-playwright')) {
  runVisualVerification()
    .then((res) => {
      const allPassed = res.every((r) => r.passed && r.webglErrors.length === 0);
      console.log(`\n=== VISUAL PLAYWRIGHT VERIFICATION SUMMARY ===`);
      for (const r of res) {
        console.log(`- ${r.step}: ${r.passed ? 'PASS' : 'FAIL'} (WebGL errs: ${r.webglErrors.length}, Dark pixels: ${r.metrics.darkBodyPixels ?? 'n/a'}, Screenshot: ${path.basename(r.screenshotPath)})`);
      }
      process.exit(allPassed ? 0 : 1);
    })
    .catch((err) => {
      console.error('[Playwright Error]', err);
      process.exit(1);
    });
}
