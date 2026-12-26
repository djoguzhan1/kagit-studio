import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');
const DIST_DIR = path.join(ROOT, 'dist');
const OUT_DIR = path.join(os.tmpdir(), 'inktrope-visual-proof');
const PORT = 8788;
const BASE_URL = `http://127.0.0.1:${PORT}`;
const WRANGLER_PKG = 'wrangler@4.177.0';

function findLocalChromiumExecutable() {
  const localAppData = process.env.LOCALAPPDATA || '';
  const pwRoot = path.join(localAppData, 'ms-playwright');
  const candidates = [];

  if (fs.existsSync(pwRoot)) {
    const entries = fs.readdirSync(pwRoot, { withFileTypes: true });
    const fullBrowsers = entries
      .filter((e) => e.isDirectory() && /^chromium-\d+$/.test(e.name))
      .sort((a, b) => Number(b.name.split('-')[1]) - Number(a.name.split('-')[1]));
    for (const dir of fullBrowsers) {
      candidates.push(path.join(pwRoot, dir.name, 'chrome-win64', 'chrome.exe'));
      candidates.push(path.join(pwRoot, dir.name, 'chrome-linux', 'chrome'));
    }
    const headlessShells = entries
      .filter((e) => e.isDirectory() && /^chromium_headless_shell-\d+$/.test(e.name))
      .sort((a, b) => Number(b.name.split('-')[1]) - Number(a.name.split('-')[1]));
    for (const dir of headlessShells) {
      candidates.push(
        path.join(pwRoot, dir.name, 'chrome-headless-shell-win64', 'chrome-headless-shell.exe')
      );
    }
  }

  candidates.push('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe');
  candidates.push('C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe');

  for (const c of candidates) {
    if (c && fs.existsSync(c)) return c;
  }
  return undefined;
}

async function launchChromium() {
  try {
    return await chromium.launch({ headless: true });
  } catch (err) {
    const fallbackPath = findLocalChromiumExecutable();
    if (!fallbackPath) throw err;
    console.log(`[visual-proof] Using installed Chromium executable: ${fallbackPath}`);
    return await chromium.launch({ headless: true, executablePath: fallbackPath });
  }
}

function runWranglerSync(args) {
  const cmd = process.platform === 'win32' ? 'cmd.exe' : 'npx';
  const finalArgs =
    process.platform === 'win32'
      ? ['/d', '/s', '/c', `npx --yes ${WRANGLER_PKG} ${args.map(quoteWinArg).join(' ')}`]
      : ['--yes', WRANGLER_PKG, ...args];
  const res = spawnSync(cmd, finalArgs, {
    cwd: ROOT,
    stdio: 'inherit',
  });
  if (res.status !== 0) {
    throw new Error(`wrangler ${args.join(' ')} failed with exit code ${res.status}`);
  }
}

function quoteWinArg(arg) {
  if (!/[\s"&|<>^()]/.test(arg)) return arg;
  return `"${arg.replace(/"/g, '\\"')}"`;
}

function spawnWranglerDev(tmpD1Dir) {
  const args = ['dev', '--local', '--port', String(PORT), '--persist-to', tmpD1Dir, '--ip', '127.0.0.1'];
  if (process.platform === 'win32') {
    const cmdLine = `npx --yes ${WRANGLER_PKG} ${args.map(quoteWinArg).join(' ')}`;
    return spawn('cmd.exe', ['/d', '/s', '/c', cmdLine], {
      cwd: ROOT,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    });
  }
  return spawn('npx', ['--yes', WRANGLER_PKG, ...args], {
    cwd: ROOT,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
}

function killProcessTree(proc) {
  if (!proc || proc.killed || proc.exitCode !== null) return;
  if (process.platform === 'win32' && proc.pid) {
    spawnSync('taskkill', ['/pid', String(proc.pid), '/t', '/f'], { stdio: 'ignore' });
  } else {
    try {
      proc.kill('SIGTERM');
    } catch {
      // ignore
    }
  }
}

async function waitForServerReady(timeoutMs = 45_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${BASE_URL}/api/engine/status`, {
        signal: AbortSignal.timeout(2_500),
      });
      if (res.ok) {
        const json = await res.json();
        if (json?.ok === true && json?.status === 'disconnected') {
          return;
        }
      }
    } catch {
      // retry until ready
    }
    await new Promise((r) => setTimeout(r, 400));
  }
  throw new Error(`Timed out waiting for local wrangler dev at ${BASE_URL}/api/engine/status`);
}

async function createRealShareShowcase() {
  const heroPath = path.join(ROOT, 'public', 'assets', 'sample-hero.png');
  const heroBytes = fs.readFileSync(heroPath);
  const dataUrl = `data:image/png;base64,${heroBytes.toString('base64')}`;

  const snapshot = {
    v: 2,
    kind: 'actor-showcase',
    actorName: 'Şapkalı Baron',
    sourceKind: 'sample',
    sourceImageDataUrl: dataUrl,
    width: 566,
    height: 680,
    gateStates: {
      gate0: 'disconnected',
      gate1: 'disconnected',
      gate2: 'disconnected',
      gate3: 'disconnected',
    },
    scenePreset: 'wave',
    speechText: 'Merhaba! Çizgim bende kaldı.',
    createdAt: new Date().toISOString(),
  };

  const deflated = zlib.deflateRawSync(Buffer.from(JSON.stringify(snapshot), 'utf8'));
  const payloadB64 = deflated.toString('base64url');
  if (!/^[A-Za-z0-9_-]+$/.test(payloadB64)) {
    throw new Error('Generated payloadB64 is not dotless Base64URL');
  }

  const res = await fetch(`${BASE_URL}/api/share`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Origin: BASE_URL,
    },
    body: JSON.stringify({
      kind: 'actor-showcase',
      payloadB64,
      mimeType: 'application/x-inktrope-actor-showcase',
    }),
  });

  if (!res.ok) {
    const body = await res.text();
    throw new Error(`POST /api/share failed (${res.status}): ${body}`);
  }
  const json = await res.json();
  if (!json?.id || typeof json.id !== 'string') {
    throw new Error(`POST /api/share did not return valid id: ${JSON.stringify(json)}`);
  }
  return json.id;
}

async function waitForStablePaint(page) {
  await page.evaluate(async () => {
    if (document.fonts && document.fonts.ready) {
      await document.fonts.ready;
    }
    const imgs = Array.from(document.querySelectorAll('img'));
    await Promise.all(
      imgs.map((img) =>
        img.complete
          ? Promise.resolve()
          : new Promise((resolve) => {
              img.addEventListener('load', resolve, { once: true });
              img.addEventListener('error', resolve, { once: true });
            })
      )
    );
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  });
}

async function assertViewAssertions(page, label) {
  const report = await page.evaluate(() => {
    const overflow = document.documentElement.scrollWidth - window.innerWidth;
    const sub12 = [];
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      const text = (node.nodeValue || '').trim();
      if (!text) continue;
      const el = node.parentElement;
      if (!el) continue;
      const style = getComputedStyle(el);
      if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) {
        continue;
      }
      const rect = el.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) continue;
      const fsPx = parseFloat(style.fontSize);
      if (Number.isFinite(fsPx) && fsPx < 11.99) {
        sub12.push({ text: text.slice(0, 40), fontSize: fsPx, tag: el.tagName });
      }
    }

    // Toast zero-overlap check (P6-D6)
    const toastOverlaps = [];
    const toastBar = document.querySelector('[data-toast-bar="true"]');
    if (toastBar) {
      const tr = toastBar.getBoundingClientRect();
      if (tr.width > 0 && tr.height > 0) {
        const targets = [
          ...Array.from(document.querySelectorAll('header, main, footer, [data-pegbar="true"], h1, main section')),
        ];
        for (const el of targets) {
          const r = el.getBoundingClientRect();
          if (r.width === 0 || r.height === 0) continue;
          const intersects =
            tr.left < r.right - 0.5 &&
            tr.right > r.left + 0.5 &&
            tr.top < r.bottom - 0.5 &&
            tr.bottom > r.top + 0.5;
          if (intersects) {
            toastOverlaps.push({
              tag: el.tagName,
              attr: el.getAttribute('data-pegbar') ? 'pegbar' : el.className.toString().slice(0, 40),
              toastBottom: Math.round(tr.bottom),
              targetTop: Math.round(r.top),
            });
          }
        }
      }
    }

    return {
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
      overflow,
      sub12,
      toastOverlaps,
    };
  });

  if (report.overflow > 0) {
    throw new Error(
      `[${label}] Horizontal overflow detected: scrollWidth=${report.scrollWidth} > innerWidth=${report.innerWidth}`
    );
  }
  if (report.sub12.length > 0) {
    throw new Error(
      `[${label}] Font size below 12px detected: ${JSON.stringify(report.sub12.slice(0, 5))}`
    );
  }
  if (report.toastOverlaps.length > 0) {
    throw new Error(
      `[${label}] Toast overlaps page content: ${JSON.stringify(report.toastOverlaps.slice(0, 5))}`
    );
  }
}

async function assertDropzoneHeroLayout(page, label) {
  const rowInfo = await page.evaluate(() => {
    const btns = Array.from(document.querySelectorAll('#drawing-dropzone button')).filter((b) => {
      const r = b.getBoundingClientRect();
      return r.width > 0 && r.height > 0;
    });
    return btns.map((b) => ({
      text: (b.textContent || '').trim(),
      top: Math.round(b.getBoundingClientRect().top),
      width: Math.round(b.getBoundingClientRect().width),
    }));
  });
  if (rowInfo.length !== 3) {
    throw new Error(`[${label}] Expected 3 dropzone buttons, got ${JSON.stringify(rowInfo)}`);
  }
  const [primaryBtn, secondaryBtn, sampleBtn] = rowInfo;
  if (primaryBtn.top >= secondaryBtn.top - 10) {
    throw new Error(
      `[${label}] Expected primary button stacked above 2-button row: ${JSON.stringify(rowInfo)}`
    );
  }
  if (Math.abs(secondaryBtn.top - sampleBtn.top) > 2) {
    throw new Error(
      `[${label}] Expected secondary & sample buttons on same row: ${JSON.stringify(rowInfo)}`
    );
  }
}

async function switchThemeAndLocale(page, theme, locale) {
  await page.evaluate(
    ({ nextTheme, nextLocale }) => {
      localStorage.setItem(
        'inktrope:ui-prefs:v2',
        JSON.stringify({ theme: nextTheme, locale: nextLocale })
      );
    },
    { nextTheme: theme, nextLocale: locale }
  );
  await page.reload({ waitUntil: 'networkidle' });
  await waitForStablePaint(page);
}

async function capture(page, fileName, label, { fullPage = true } = {}) {
  await waitForStablePaint(page);
  await assertViewAssertions(page, label);
  const target = path.join(OUT_DIR, fileName);
  await page.screenshot({ path: target, fullPage });
  console.log(`[PASS] ${label} -> ${target}`);
}

async function main() {
  if (!fs.existsSync(path.join(DIST_DIR, 'index.html'))) {
    throw new Error('dist/index.html not found. Run `npm run build` first.');
  }

  fs.rmSync(OUT_DIR, { recursive: true, force: true });
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const tmpD1Dir = fs.mkdtempSync(path.join(os.tmpdir(), 'inktrope-d1-'));
  let wranglerProc = null;
  let browser = null;

  try {
    console.log(`[visual-proof] Applying local D1 migrations to ${tmpD1Dir}...`);
    runWranglerSync(['d1', 'migrations', 'apply', 'DB', '--local', '--persist-to', tmpD1Dir, '-y']);

    console.log(`[visual-proof] Starting local wrangler dev on ${BASE_URL}...`);
    wranglerProc = spawnWranglerDev(tmpD1Dir);
    let stderrTail = '';
    wranglerProc.stderr?.on('data', (chunk) => {
      stderrTail = (stderrTail + chunk.toString()).slice(-2000);
    });
    wranglerProc.stdout?.on('data', () => {
      // keep pipe drained
    });

    try {
      await waitForServerReady();
    } catch (err) {
      throw new Error(`${err.message}\nWrangler stderr:\n${stderrTail}`);
    }

    const shareId = await createRealShareShowcase();
    console.log(`[visual-proof] Created real local D1 share showcase: /s/${shareId}`);

    browser = await launchChromium();
    const consoleErrors = [];
    const pageErrors = [];

    const attachErrorListeners = (page, ctxName) => {
      page.on('console', (msg) => {
        if (msg.type() === 'error') {
          consoleErrors.push(`[${ctxName}] ${msg.text()}`);
        }
      });
      page.on('pageerror', (err) => {
        pageErrors.push(`[${ctxName}] ${err.message}`);
      });
    };

    // =========================================================================
    // Main Desktop Context (1440×900) — V2 Obsidian Default (cinema) + Secondary (paper)
    // Flows 1, 1b (ATF), 2, 4, 6, 8, 9, 10a, 11a, 11c
    // =========================================================================
    const desktopCtx = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      locale: 'tr-TR',
    });
    const dPage = await desktopCtx.newPage();
    attachErrorListeners(dPage, 'desktop');

    // Shot 1: Showcase Desktop Cinema TR (V2 default Obsidian X-Ray)
    await dPage.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
    await assertDropzoneHeroLayout(dPage, '01 Showcase Desktop Cinema TR');
    await capture(dPage, '01-showcase-desktop-cinema-tr.png', '01 Showcase Desktop Cinema TR');

    // Shot 1b: Above-the-fold proof at 1440×900 (hero monitor fits cleanly inside viewport)
    const heroBottom = await dPage.evaluate(() => {
      const stage = document.querySelector('[data-hero-pane="right"]');
      return stage ? Math.round(stage.getBoundingClientRect().bottom) : -1;
    });
    if (heroBottom <= 0 || heroBottom > 900) {
      throw new Error(`[01b] Hero monitor exceeds 1440×900 first viewport: bottom=${heroBottom}px`);
    }
    await capture(dPage, '01b-showcase-atf-1440x900.png', `01b Showcase ATF 1440x900 (bottom=${heroBottom}px)`, {
      fullPage: false,
    });

    // Shot 2: Showcase Desktop Paper EN (secondary Modern Cel Light Table)
    await switchThemeAndLocale(dPage, 'paper', 'en');
    await assertDropzoneHeroLayout(dPage, '02 Showcase Desktop Paper EN');
    await capture(dPage, '02-showcase-desktop-paper-en.png', '02 Showcase Desktop Paper EN');

    // Switch back to Cinema TR for core flow
    await switchThemeAndLocale(dPage, 'cinema', 'tr');

    // Load sample actor via real button + upload a real PNG file so Cast has 2 actors
    await dPage.getByRole('button', { name: /Şapkalı Baron'u Aç/i }).click();
    await dPage.waitForURL(`${BASE_URL}/cast`, { timeout: 15_000 });
    await dPage.waitForSelector('h1', { timeout: 10_000 });

    // Also add an uploaded PNG drawing via the Cast "Yeni Çizim Ekle" dropzone
    await dPage.getByRole('button', { name: /Yeni Çizim Ekle|Çizim Ekle/i }).click();
    const heroPath = path.join(ROOT, 'public', 'assets', 'sample-hero.png');
    await dPage.locator('input[type="file"][accept*="image/png"]').setInputFiles(heroPath);
    await dPage.waitForTimeout(800);
    await waitForStablePaint(dPage);

    // Shot 4: Cast Desktop Cinema TR
    await capture(dPage, '04-cast-desktop-cinema-tr.png', '04 Cast Desktop Cinema TR');

    // Navigate to Actor Studio for the first actor
    await dPage.getByRole('button', { name: /Stüdyoda Aç/i }).first().click();
    await dPage.waitForURL(/\/studio\/.+/, { timeout: 15_000 });
    await dPage.waitForSelector('#studio-tab-sheet', { timeout: 10_000 });
    const studioUrl = dPage.url();

    // Shot 6: Studio Tab 1 Character Sheet Desktop Cinema TR
    await capture(dPage, '06-studio-sheet-desktop-cinema-tr.png', '06 Studio Sheet Desktop Cinema TR');

    // Shot 8: Studio Tab 2 Live Actor & X-Ray ON Desktop Cinema TR + Honesty Lock Check
    await dPage.locator('#studio-tab-xray').click();
    await dPage.waitForSelector('#studio-tab-xray[aria-selected="true"]', { timeout: 10_000 });
    await dPage.getByRole('switch', { name: /X-Ray/i }).click();
    await dPage.waitForSelector('[data-xray-active="true"]');
    await dPage.waitForTimeout(260);
    const xrayHonesty = await dPage.evaluate(() => {
      const panel = document.querySelector('#studio-panel-xray');
      if (!panel) return { lines: -1, ranges: -1, layers: 0, eyeSlot: false, h2Truncated: true };
      const h2 = panel.querySelector('h2');
      return {
        lines: panel.querySelectorAll('line').length,
        ranges: panel.querySelectorAll('input[type="range"]').length,
        layers: panel.querySelectorAll('[data-xray-layer]').length,
        eyeSlot: Boolean(panel.querySelector('[data-xray-eye-slot="true"]')),
        h2Truncated: h2 ? h2.scrollWidth > h2.clientWidth + 1 : true,
      };
    });
    if (
      xrayHonesty.lines > 0 ||
      xrayHonesty.ranges > 0 ||
      xrayHonesty.layers !== 8 ||
      !xrayHonesty.eyeSlot ||
      xrayHonesty.h2Truncated
    ) {
      throw new Error(`[08] LiveActorXRayTab honesty/layout check failed: ${JSON.stringify(xrayHonesty)}`);
    }
    await capture(dPage, '08-studio-xray-desktop-cinema-tr.png', '08 Studio X-Ray Desktop Cinema TR');

    // Shot 9: Studio Tab 2 Live Actor & X-Ray ON Desktop Paper EN
    await switchThemeAndLocale(dPage, 'paper', 'en');
    if (dPage.url() !== studioUrl) {
      throw new Error(`Expected reload on ${studioUrl} to preserve route, got ${dPage.url()}`);
    }
    await dPage.locator('#studio-tab-xray').click();
    await dPage.waitForSelector('#studio-tab-xray[aria-selected="true"]', { timeout: 10_000 });
    await dPage.getByRole('switch', { name: /X-Ray/i }).click();
    await dPage.waitForSelector('[data-xray-active="true"]');
    await dPage.waitForTimeout(260);
    await capture(dPage, '09-studio-xray-desktop-paper-en.png', '09 Studio X-Ray Desktop Paper EN');

    // Shot 10a: Studio Tab 3 Scene Director Desktop Cinema TR
    await switchThemeAndLocale(dPage, 'cinema', 'tr');
    if (dPage.url() !== studioUrl) {
      throw new Error(`Expected reload #2 on ${studioUrl} to preserve route, got ${dPage.url()}`);
    }
    await dPage.locator('#studio-tab-scene').click({ timeout: 10_000 });
    await dPage.waitForSelector('#studio-tab-scene[aria-selected="true"]', { timeout: 10_000 });
    await dPage.waitForSelector('#scene-speech-text');
    await dPage.fill('#scene-speech-text', 'Selam! Ben çizimden geldim.');
    await dPage.waitForTimeout(260);
    const sceneProgressCount = await dPage.evaluate(() => {
      const panel = document.querySelector('#studio-panel-scene');
      return panel ? panel.querySelectorAll('progress, [role="progressbar"]').length : -1;
    });
    if (sceneProgressCount !== 0) {
      throw new Error(`[10a] SceneDirectorTab must contain 0 progressbars, got ${sceneProgressCount}`);
    }
    await capture(dPage, '10a-studio-scene-desktop-cinema-tr.png', '10a Studio Scene Desktop Cinema TR');

    // Legacy redirect proof (P6-D3): /?s=${shareId} -> /s/${shareId}
    await dPage.goto(`${BASE_URL}/?s=${shareId}`, { waitUntil: 'networkidle' });
    await dPage.waitForURL(`${BASE_URL}/s/${shareId}`, { timeout: 10_000 });
    await dPage.waitForSelector('#share-compare-tab-sheet', { timeout: 10_000 });
    await waitForStablePaint(dPage);
    const redirectedHeading = (await dPage.locator('h1').first().textContent()) || '';
    if (dPage.url() !== `${BASE_URL}/s/${shareId}` || !redirectedHeading.includes('Şapkalı Baron')) {
      throw new Error(
        `Legacy /?s=${shareId} redirect proof failed: url=${dPage.url()} heading=${redirectedHeading}`
      );
    }
    console.log(`[PASS] Legacy /?s=${shareId} -> /s/${shareId} redirect verified`);

    // Shot 11a: Share Showcase Desktop Cinema TR (real /api/share/:id from local D1)
    await capture(dPage, '11a-share-desktop-cinema-tr.png', '11a Share Desktop Cinema TR');

    // P6-D8a: Verify slider 0% / 100% leaves zero residual pane width
    const slider = dPage.getByRole('slider');
    await slider.focus();
    await dPage.keyboard.press('Home');
    const leftAtZero = await dPage.evaluate(() => {
      const el = document.querySelector('[data-share-pane="left"]');
      return el ? el.getBoundingClientRect().width : -1;
    });
    await dPage.keyboard.press('End');
    const rightAtHundred = await dPage.evaluate(() => {
      const el = document.querySelector('[data-share-pane="right"]');
      return el ? el.getBoundingClientRect().width : -1;
    });
    if (leftAtZero > 0.5 || rightAtHundred > 0.5) {
      throw new Error(
        `[11a] Share slider edge panes did not close cleanly: left@0%=${leftAtZero}px right@100%=${rightAtHundred}px`
      );
    }
    console.log(`[PASS] Share slider 0%/100% clean clip (left=${leftAtZero}px, right=${rightAtHundred}px)`);

    // Shot 11c: Share Showcase Desktop Paper EN
    await switchThemeAndLocale(dPage, 'paper', 'en');
    if (dPage.url() !== `${BASE_URL}/s/${shareId}`) {
      throw new Error(`Expected reload on /s/${shareId} to preserve route, got ${dPage.url()}`);
    }
    await dPage.waitForSelector('#share-compare-tab-sheet', { timeout: 10_000 });
    await capture(dPage, '11c-share-desktop-paper-en.png', '11c Share Desktop Paper EN');

    await desktopCtx.close();

    // =========================================================================
    // Mobile Context (390×844) — Shots 3, 5, 7, 10b, 11b (Cinema TR)
    // =========================================================================
    const mobileCtx = await browser.newContext({
      viewport: { width: 390, height: 844 },
      locale: 'tr-TR',
      isMobile: true,
      hasTouch: true,
    });
    const mPage = await mobileCtx.newPage();
    attachErrorListeners(mPage, 'mobile');

    // Shot 3: Showcase Mobile Cinema TR (+ single-line top stamp check)
    await mPage.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
    await waitForStablePaint(mPage);
    const heroMobileStampHeight = await mPage.evaluate(() => {
      const stamp = Array.from(document.querySelectorAll('span')).find((s) =>
        (s.textContent || '').includes('Örnek Vitrin · STRATA 2.5D Önizleme')
      );
      return stamp ? Math.round(stamp.getBoundingClientRect().height) : -1;
    });
    if (heroMobileStampHeight <= 0 || heroMobileStampHeight > 28) {
      throw new Error(
        `[03] Mobile HeroXRayStage top stamp must stay single-line (<=28px), got ${heroMobileStampHeight}px`
      );
    }
    await capture(mPage, '03-showcase-mobile-cinema-tr.png', '03 Showcase Mobile Cinema TR');

    // Create sample actor in mobile context for Cast & Studio shots
    await mPage.getByRole('button', { name: /Şapkalı Baron'u Aç/i }).click();
    await mPage.waitForURL(`${BASE_URL}/cast`, { timeout: 15_000 });
    await waitForStablePaint(mPage);

    // Shot 5: Cast Mobile Cinema TR
    await capture(mPage, '05-cast-mobile-cinema-tr.png', '05 Cast Mobile Cinema TR');

    // Shot 7: Studio Tab 1 Sheet Mobile Cinema TR (+ header zero-overlap check)
    await mPage.getByRole('button', { name: /Stüdyoda Aç/i }).first().click();
    await mPage.waitForURL(/\/studio\/.+/, { timeout: 15_000 });
    await mPage.waitForSelector('#studio-tab-sheet', { timeout: 10_000 });
    await waitForStablePaint(mPage);
    const mobileStudioDockOverlap = await mPage.evaluate(() => {
      const dock = document.querySelector('main > header');
      if (!dock) return false;
      const backBtn = dock.querySelector('button');
      const stamp = Array.from(dock.querySelectorAll('span')).find((s) =>
        (s.textContent || '').includes('STRATA 2.5D')
      );
      if (!backBtn || !stamp) return false;
      const a = backBtn.getBoundingClientRect();
      const b = stamp.getBoundingClientRect();
      return a.left < b.right - 0.5 && a.right > b.left + 0.5 && a.top < b.bottom - 0.5 && a.bottom > b.top + 0.5;
    });
    if (mobileStudioDockOverlap) {
      throw new Error('[07] Mobile ActorStudioView header dock back button overlaps status stamp');
    }
    await capture(mPage, '07-studio-sheet-mobile-cinema-tr.png', '07 Studio Sheet Mobile Cinema TR');

    // Shot 10b: Studio Tab 3 Scene Mobile Cinema TR
    await mPage.locator('#studio-tab-scene').click();
    await mPage.waitForSelector('#studio-tab-scene[aria-selected="true"]', { timeout: 10_000 });
    await mPage.waitForSelector('#scene-speech-text', { timeout: 10_000 });
    await mPage.waitForTimeout(260);
    await capture(mPage, '10b-studio-scene-mobile-cinema-tr.png', '10b Studio Scene Mobile Cinema TR');

    // Shot 11b: Share Showcase Mobile Cinema TR
    await mPage.goto(`${BASE_URL}/s/${shareId}`, { waitUntil: 'networkidle' });
    await mPage.waitForSelector('#share-compare-tab-sheet', { timeout: 10_000 });
    await waitForStablePaint(mPage);
    const mobileStampHeight = await mPage.evaluate(() => {
      const panel = document.querySelector('#share-compare-panel-sheet');
      const stamp = panel?.querySelector('span.whitespace-nowrap');
      return stamp ? stamp.getBoundingClientRect().height : -1;
    });
    if (mobileStampHeight <= 0 || mobileStampHeight > 28) {
      throw new Error(
        `[11b] Mobile right-pane stamp must stay single-line (<=28px), got ${mobileStampHeight}px`
      );
    }
    await capture(mPage, '11b-share-mobile-cinema-tr.png', '11b Share Mobile Cinema TR');

    await mobileCtx.close();

    // =========================================================================
    // Shot 12 Isolated Mobile Context (390×844) — SwUpdateBanner + StorageHealthBanner + Modals
    // Real QuotaExceededError via indexedDB.open (0 production test hooks!)
    // =========================================================================
    const bannerCtx = await browser.newContext({
      viewport: { width: 390, height: 844 },
      locale: 'tr-TR',
      isMobile: true,
      hasTouch: true,
    });
    const bPage = await bannerCtx.newPage();
    attachErrorListeners(bPage, 'mobile-banners');

    await bPage.addInitScript(() => {
      const fakeOpen = () => {
        throw new DOMException('Quota exceeded', 'QuotaExceededError');
      };
      try {
        Object.defineProperty(window.indexedDB, 'open', {
          configurable: true,
          value: fakeOpen,
        });
      } catch {
        try {
          Object.defineProperty(window, 'indexedDB', {
            configurable: true,
            value: {
              open: fakeOpen,
              deleteDatabase: fakeOpen,
            },
          });
        } catch {
          // ignore
        }
      }
    });

    await bPage.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
    await bPage.evaluate(() => {
      window.__inktropeSwUpdateReady = true;
      window.dispatchEvent(new CustomEvent('inktrope:sw-update-ready'));
    });
    await bPage.waitForSelector('[data-storage-mode="memory-fallback"]', { timeout: 10_000 });
    await bPage.waitForSelector('[role="status"]', { timeout: 10_000 });
    await waitForStablePaint(bPage);

    // Assert zero overlap between top banners and bottom action buttons
    const overlapCheck = await bPage.evaluate(() => {
      const banners = [
        document.querySelector('[data-storage-mode]'),
        ...Array.from(document.querySelectorAll('[role="status"]')).filter((el) =>
          el.textContent?.includes('güncel') || el.textContent?.includes('Yeni') || el.textContent?.includes('Update')
        ),
      ].filter(Boolean);

      const bannerRects = banners.map((b) => ({
        tag: b.getAttribute('role') || b.tagName,
        rect: b.getBoundingClientRect(),
      }));

      // Verify neither banner is fixed to bottom
      const fixedBottomBanners = banners.filter((b) => {
        const s = getComputedStyle(b);
        return s.position === 'fixed' && parseFloat(s.bottom) < 200;
      });

      const dropzoneBtns = Array.from(
        document.querySelectorAll('#drawing-dropzone button, footer button')
      ).map((btn) => ({
        label: (btn.textContent || '').trim().slice(0, 40),
        rect: btn.getBoundingClientRect(),
      }));

      const overlaps = [];
      for (const b of bannerRects) {
        for (const btn of dropzoneBtns) {
          if (btn.rect.width === 0 || btn.rect.height === 0) continue;
          const intersects =
            b.rect.left < btn.rect.right &&
            b.rect.right > btn.rect.left &&
            b.rect.top < btn.rect.bottom &&
            b.rect.bottom > btn.rect.top;
          if (intersects) {
            overlaps.push({ banner: b.tag, button: btn.label });
          }
        }
      }
      return {
        bannerCount: bannerRects.length,
        fixedBottomCount: fixedBottomBanners.length,
        overlaps,
      };
    });

    if (overlapCheck.bannerCount < 2) {
      throw new Error(`Expected both StorageHealthBanner and SwUpdateBanner visible, got ${overlapCheck.bannerCount}`);
    }
    if (overlapCheck.fixedBottomCount > 0) {
      throw new Error(`Banner must NEVER be fixed at bottom (found ${overlapCheck.fixedBottomCount})`);
    }
    if (overlapCheck.overlaps.length > 0) {
      throw new Error(`Banner overlaps action button(s): ${JSON.stringify(overlapCheck.overlaps)}`);
    }

    await capture(bPage, '12a-banners-mobile-cinema-tr.png', '12a Banners Mobile Cinema TR (0 overlap)', {
      fullPage: false,
    });

    // Shot 12b: AccountModal open on mobile
    await bPage.locator('header button').last().click();
    await bPage.waitForSelector('#account-modal-title', { timeout: 10_000 });
    await bPage.waitForTimeout(260);
    await capture(bPage, '12b-account-modal-mobile-cinema-tr.png', '12b AccountModal Mobile Cinema TR', {
      fullPage: false,
    });
    await bPage.getByRole('dialog').getByRole('button', { name: /Kapat/i }).click();
    await bPage.waitForSelector('#account-modal-title', { state: 'detached', timeout: 10_000 });

    // Shot 12c: LegalPolicyModal open on mobile
    await bPage.locator('footer button').first().click();
    await bPage.waitForSelector('#legal-modal-title', { timeout: 10_000 });
    await bPage.waitForTimeout(260);
    await capture(bPage, '12c-legal-modal-mobile-cinema-tr.png', '12c LegalPolicyModal Mobile Cinema TR', {
      fullPage: false,
    });

    // P6-D10: Live WAI-ARIA Tabs keyboard navigation proof on LegalPolicyModal
    await bPage.locator('#legal-tab-privacy').focus();
    const checkTab = async (key, expectedId) => {
      await bPage.keyboard.press(key);
      const state = await bPage.evaluate(() => ({
        activeId: document.activeElement?.id ?? '',
        selected: document.activeElement?.getAttribute('aria-selected') ?? '',
      }));
      if (state.activeId !== expectedId || state.selected !== 'true') {
        throw new Error(
          `[12c] LegalPolicyModal keyboard "${key}" expected ${expectedId} (selected=true), got ${JSON.stringify(state)}`
        );
      }
    };
    await checkTab('ArrowRight', 'legal-tab-terms');
    await checkTab('End', 'legal-tab-storage');
    await checkTab('Home', 'legal-tab-privacy');
    await checkTab('ArrowLeft', 'legal-tab-storage');
    console.log('[PASS] LegalPolicyModal WAI-ARIA keyboard navigation verified');

    await bannerCtx.close();

    // Final error check (ignore expected QuotaExceeded console warnings only? No, assert zero console.error & zero pageerror!)
    if (consoleErrors.length > 0) {
      throw new Error(`console.error detected (${consoleErrors.length}):\n${consoleErrors.join('\n')}`);
    }
    if (pageErrors.length > 0) {
      throw new Error(`pageerror detected (${pageErrors.length}):\n${pageErrors.join('\n')}`);
    }

    console.log(`\n[visual-proof] ALL 12 SHOT GROUPS PASSED (0 console.error, 0 pageerror, 0 overflow, 0 sub-12px, 0 overlap)`);
    console.log(`[visual-proof] Output directory: ${OUT_DIR}`);
  } finally {
    if (browser) {
      await browser.close().catch(() => {});
    }
    killProcessTree(wranglerProc);
    // Give Windows a brief moment to release D1 SQLite locks before removing temp dir
    await new Promise((r) => setTimeout(r, 400));
    try {
      fs.rmSync(tmpD1Dir, { recursive: true, force: true });
    } catch {
      // best effort cleanup
    }
    try {
      const wranglerTmpDir = path.join(ROOT, '.wrangler', 'tmp');
      if (fs.existsSync(wranglerTmpDir)) {
        fs.rmSync(wranglerTmpDir, { recursive: true, force: true });
      }
      const wranglerDir = path.join(ROOT, '.wrangler');
      if (fs.existsSync(wranglerDir) && fs.readdirSync(wranglerDir).length === 0) {
        fs.rmSync(wranglerDir, { recursive: true, force: true });
      }
    } catch {
      // best effort cleanup
    }
  }
}

main().catch((err) => {
  console.error('[visual-proof] FAILED:', err);
  process.exit(1);
});
