import fs from 'node:fs';
import path from 'node:path';
import ts from 'typescript';
import { describe, expect, it } from 'vitest';

const ROOT = process.cwd();
const SRC_DIR = path.join(ROOT, 'src');
const DIST_ASSETS_DIR = path.join(ROOT, 'dist', 'assets');

// ============================================================================
// Master Plan v1.2 — Bölüm 1.2 Forbidden Jargon Gate (+ English `puppets?`)
// ============================================================================

const CASE_SENSITIVE_FORBIDDEN_PATTERNS: readonly RegExp[] = [
  /(?<![\p{L}\p{N}_])USE_3D_RIG(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])BYOK(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])MULTIPLY(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])TMJ(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])IK(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])PSD(?![\p{L}\p{N}_])/u,
];

const CASE_INSENSITIVE_FORBIDDEN_PATTERNS: readonly RegExp[] = [
  // Legacy brand & legacy product surfaces
  /(?<![\p{L}\p{N}_])k[aâ]ğ[ıiIİ]t\s*studio(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])kag[ıiIİ]t[\s-]*studio(?![\p{L}\p{N}_])/iu,
  /\.kag[ıiIİ]t(?:\.z[ıiIİ]p|25d)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])2601\s*TL(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])A4\s*(?:defter|flipbook|taray[ıiIİ]c[ıiIİ]|cep|k[aâ][gğ][ıiIİ]t\s*tarama)\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])flipbooks?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:soğan\s*zar\p{L}*|onion\s*skins?)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])kare\s*kare\s*[çc][ıiIİ]z\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])k[aâ]ğ[ıiIİ]t\s*kamera\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])paper\s*cameras?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])7\s*(?:evrensel\s*)?yarat[ıiIİ]k\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])kukla\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])talking\s*puppets?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])puppets?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])mini\s*films?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])1\s*[–-]\s*6\s*(?:oyuncu\p{L}*|actors?)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])AI\s*Helpers?(?![\p{L}\p{N}_])/iu,

  // 3D / Mesh / Rig / Shader / Animation engineering jargon
  /(?<![\p{L}\p{N}_])(?:GLBs?|glTF|QuadriFlow|TRELLIS(?:\.2)?|TripoSG|MV-Adapter|SAM-?2(?:\.1)?|DINOv3)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:DQS|Dual\s*Quaternion|ARAP|XPBD|Verlet|CDT|Delaunay|Biharmonic|FFD|FACS|PSD\s*Morph)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:psd_[a-z0-9_]+)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:blendshapes?|vert(?:ex|ices)|voxels?|non-?manifold|watertight|subsurf|sobel|inverted\s*hulls?)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:WebGL2?|VRAM|draw\s*calls?|scanlines?|rasterizers?|shaders?|UV\s*atlas|Poisson|Laplacian|Pl[üu]cker|albedo)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:skinning|weight\s*maps?|pin\s*layouts?|bone\s*chains?|visemes?)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])rig(?:s|ged|ging)?(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:FPS|G-?Pen|X-?Sheet|mesh(?:es)?|keyframes?|sprite\s*sheets?|WebM|ProRes)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])16\s*:\s*9(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])kement\p{L}*(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])tutma\s*:?\s*[×x]\s*\d+(?![\p{L}\p{N}_])/iu,

  // Infra / API / OAuth / security / browser error jargon
  /(?<![\p{L}\p{N}_])(?:Gemini\s*API|API\s*Key|APIs?|OAuth2?|Cloudflare|Workers\s*AI|Modal\s*GPU|RunPod|Hetzner|Neurons)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:IndexedDB|OPFS|localStorage|sessionStorage|Service\s*Worker|BroadcastChannel|DOMException|AbortController|SQLite|ChunkLoadError)(?![\p{L}\p{N}_])/iu,
  /(?<![\p{L}\p{N}_])(?:CORS|CSRF|PBKDF2|PKCE|Base64(?:URL)?|MIME|SVGs?|XSS|JSONB?)(?![\p{L}\p{N}_])/iu,
];

function findForbiddenCopyMatches(text: string): RegExp[] {
  const trLower = text.normalize('NFC').toLocaleLowerCase('tr-TR');
  const hits: RegExp[] = [];
  for (const pat of CASE_SENSITIVE_FORBIDDEN_PATTERNS) {
    if (pat.test(text)) hits.push(pat);
  }
  for (const pat of CASE_INSENSITIVE_FORBIDDEN_PATTERNS) {
    if (pat.test(text) || pat.test(trLower)) hits.push(pat);
  }
  return hits;
}

/**
 * Applies the narrow Master Plan v1.2 masking exception ONLY inside
 * `<!-- legal-subprocessor-disclosure-start --> ... <!-- legal-subprocessor-disclosure-end -->`
 * blocks of `public/privacy/index.html`: strips HTML comments & tags first so split markup
 * (e.g. `Cloudflare <strong>Workers AI</strong>`, `Workers<span> </span>AI`, `OAuth<span>2</span>`)
 * can never bypass detection, then masks `Cloudflare` (ONLY when NOT followed by `Workers AI`)
 * and `OAuth` (NOT `OAuth2`). Both tight-collapsed and space-collapsed plains are scanned.
 */
function maskPrivacySubprocessorDisclosure(rawHtml: string): {
  html: string;
  markerBlockCount: number;
} {
  const maskPlain = (plain: string): string =>
    plain
      .replace(
        /(?<![\p{L}\p{N}_])Cloudflare(?!\s*Workers\s*AI)(?![\p{L}\p{N}_])/giu,
        '[SUBPROCESSOR]'
      )
      .replace(/(?<![\p{L}\p{N}_])OAuth(?!\s*2\b)(?![\p{L}\p{N}_])/giu, '[AUTH_PROTOCOL]');

  let markerBlockCount = 0;
  const html = rawHtml.replace(
    /<!--\s*legal-subprocessor-disclosure-start\s*-->([\s\S]*?)<!--\s*legal-subprocessor-disclosure-end\s*-->/g,
    (_full, inner: string) => {
      markerBlockCount += 1;
      const tightPlain = decodeBasicHtmlEntities(
        inner.replace(/<!--[\s\S]*?-->/g, '').replace(/<[^>]+>/g, '')
      )
        .replace(/\s+/g, ' ')
        .trim();
      const spacedPlain = decodeBasicHtmlEntities(
        inner.replace(/<!--[\s\S]*?-->/g, ' ').replace(/<[^>]+>/g, ' ')
      )
        .replace(/\s+/g, ' ')
        .trim();
      return `<p>${maskPlain(tightPlain)}</p><p>${maskPlain(spacedPlain)}</p>`;
    }
  );
  return { html, markerBlockCount };
}

function decodeBasicHtmlEntities(input: string): string {
  return input
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&nbsp;/g, ' ');
}

function collectJsonHumanStrings(node: unknown, keyName = ''): string[] {
  if (typeof node === 'string') {
    const trimmed = node.trim();
    if (!trimmed) return [];
    if (keyName.startsWith('@')) return [];
    if (['url', 'sameAs', 'image', 'screenshot', 'email', 'inLanguage', 'priceCurrency'].includes(keyName)) {
      return [];
    }
    if (/^https?:\/\//i.test(trimmed) || /^mailto:/i.test(trimmed)) return [];
    return [trimmed];
  }
  if (Array.isArray(node)) {
    return node.flatMap((item) => collectJsonHumanStrings(item, keyName));
  }
  if (node && typeof node === 'object') {
    return Object.entries(node as Record<string, unknown>).flatMap(([k, v]) =>
      collectJsonHumanStrings(v, k)
    );
  }
  return [];
}

function extractHtmlVisibleCopy(
  rawHtml: string,
  options?: { allowPrivacySubprocessorMask?: boolean }
): { segments: string[]; markerBlockCount: number } {
  let html = rawHtml;
  let markerBlockCount = 0;

  if (options?.allowPrivacySubprocessorMask) {
    const masked = maskPrivacySubprocessorDisclosure(html);
    html = masked.html;
    markerBlockCount = masked.markerBlockCount;
  }

  const segments: string[] = [];

  // Extract <meta> description / OG / Twitter visible text
  const metaTagRe = /<meta\b[^>]*>/gi;
  let metaMatch: RegExpExecArray | null;
  while ((metaMatch = metaTagRe.exec(html)) !== null) {
    const tag = metaMatch[0];
    const nameMatch = tag.match(/\b(?:name|property)\s*=\s*["']([^"']+)["']/i);
    const contentMatch = tag.match(/\bcontent\s*=\s*["']([^"']*)["']/i);
    if (!nameMatch || !contentMatch) continue;
    const key = nameMatch[1].toLowerCase();
    if (
      [
        'description',
        'application-name',
        'og:title',
        'og:description',
        'og:site_name',
        'og:image:alt',
        'twitter:title',
        'twitter:description',
      ].includes(key)
    ) {
      segments.push(decodeBasicHtmlEntities(contentMatch[1]));
    }
  }

  // Extract JSON-LD human strings without flagging technical JSON keys/types
  const ldJsonRe = /<script\b[^>]*type\s*=\s*["']application\/ld\+json["'][^>]*>([\s\S]*?)<\/script>/gi;
  let ldMatch: RegExpExecArray | null;
  while ((ldMatch = ldJsonRe.exec(html)) !== null) {
    const parsed = JSON.parse(ldMatch[1]);
    segments.push(...collectJsonHumanStrings(parsed));
  }

  // Extract <title> and visible body text (strip scripts, styles, comments, tags)
  const stripped = html
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/<script\b[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style\b[\s\S]*?<\/style>/gi, ' ')
    .replace(/<[^>]+>/g, ' ');
  const visible = decodeBasicHtmlEntities(stripped).replace(/\s+/g, ' ').trim();
  if (visible) segments.push(visible);

  return { segments, markerBlockCount };
}

function extractSvgVisibleCopy(rawSvg: string): string[] {
  const withoutComments = rawSvg.replace(/<!--[\s\S]*?-->/g, ' ');
  const texts: string[] = [];
  const nodeRe = /<(?:text|tspan|title|desc)\b[^>]*>([\s\S]*?)<\/(?:text|tspan|title|desc)>/gi;
  let m: RegExpExecArray | null;
  while ((m = nodeRe.exec(withoutComments)) !== null) {
    const clean = decodeBasicHtmlEntities(m[1].replace(/<[^>]+>/g, ' '))
      .replace(/\s+/g, ' ')
      .trim();
    if (clean) texts.push(clean);
  }
  return texts;
}

function listFiles(dir: string, exts: readonly string[]): string[] {
  if (!fs.existsSync(dir)) return [];
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...listFiles(full, exts));
    } else if (exts.some((ext) => entry.name.endsWith(ext))) {
      out.push(full);
    }
  }
  return out;
}

function rel(filePath: string): string {
  return path.relative(ROOT, filePath).replace(/\\/g, '/');
}

function resolveRelativeModule(fromFile: string, specifier: string): string | null {
  if (!specifier.startsWith('.')) return null;
  const base = path.resolve(path.dirname(fromFile), specifier);
  const candidates = [
    base,
    `${base}.ts`,
    `${base}.tsx`,
    `${base}.mts`,
    `${base}.cts`,
    path.join(base, 'index.ts'),
    path.join(base, 'index.tsx'),
  ];
  for (const cand of candidates) {
    if (fs.existsSync(cand) && fs.statSync(cand).isFile()) {
      return path.normalize(cand);
    }
  }
  return null;
}

function extractModuleSpecifiers(filePath: string): string[] {
  const code = fs.readFileSync(filePath, 'utf8');
  const kind = filePath.endsWith('.tsx') ? ts.ScriptKind.TSX : ts.ScriptKind.TS;
  const sf = ts.createSourceFile(filePath, code, ts.ScriptTarget.Latest, true, kind);
  const specs: string[] = [];

  const visit = (node: ts.Node) => {
    if (ts.isImportDeclaration(node) && ts.isStringLiteralLike(node.moduleSpecifier)) {
      specs.push(node.moduleSpecifier.text);
    } else if (ts.isExportDeclaration(node) && node.moduleSpecifier && ts.isStringLiteralLike(node.moduleSpecifier)) {
      specs.push(node.moduleSpecifier.text);
    } else if (
      ts.isCallExpression(node) &&
      node.expression.kind === ts.SyntaxKind.ImportKeyword &&
      node.arguments.length >= 1 &&
      ts.isStringLiteralLike(node.arguments[0])
    ) {
      specs.push(node.arguments[0].text);
    } else if (
      ts.isImportTypeNode(node) &&
      ts.isLiteralTypeNode(node.argument) &&
      ts.isStringLiteralLike(node.argument.literal)
    ) {
      specs.push(node.argument.literal.text);
    }
    ts.forEachChild(node, visit);
  };

  visit(sf);
  return specs;
}

function parsePngHeader(buf: Buffer): { validSignature: boolean; width: number; height: number } {
  const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const validSignature = buf.length >= 24 && buf.subarray(0, 8).equals(PNG_SIG);
  if (!validSignature) {
    return { validSignature: false, width: 0, height: 0 };
  }
  const chunkType = buf.subarray(12, 16).toString('ascii');
  if (chunkType !== 'IHDR') {
    return { validSignature: false, width: 0, height: 0 };
  }
  return {
    validSignature: true,
    width: buf.readUInt32BE(16),
    height: buf.readUInt32BE(20),
  };
}

// ============================================================================
// Suite 1: DEAD_SRC_FILES = 0
// ============================================================================
describe('Paket P6 — Gate 1: Import Graph Reachability (DEAD_SRC_FILES = 0)', () => {
  it('reaches every .ts/.tsx file under src/ from src/main.tsx (static + dynamic + re-export)', () => {
    const entry = path.normalize(path.join(SRC_DIR, 'main.tsx'));
    expect(fs.existsSync(entry)).toBe(true);

    const allSrcFiles = listFiles(SRC_DIR, ['.ts', '.tsx'])
      .filter((f) => !f.endsWith('.d.ts'))
      .map((f) => path.normalize(f));

    const visited = new Set<string>();
    const queue: string[] = [entry];

    while (queue.length > 0) {
      const current = queue.shift()!;
      if (visited.has(current)) continue;
      visited.add(current);
      for (const spec of extractModuleSpecifiers(current)) {
        const resolved = resolveRelativeModule(current, spec);
        if (resolved && !visited.has(resolved) && /\.(?:ts|tsx|mts|cts)$/.test(resolved)) {
          queue.push(resolved);
        }
      }
    }

    const deadFiles = allSrcFiles.filter((f) => !visited.has(f)).map(rel);
    expect(deadFiles).toEqual([]);
  });
});

// ============================================================================
// Suite 2: FONT_BELOW_12PX = 0 across src/, dist/assets/*.css & static pages
// ============================================================================
describe('Paket P6 — Gate 2: Ergonomic Typography Floor (FONT_BELOW_12PX = 0)', () => {
  it('has zero < 12px or < 0.75rem font declarations in src/, dist/assets/*.css, HTML, and og-card.svg', () => {
    const violations: string[] = [];

    const scanCssFontValues = (label: string, content: string) => {
      const declRe = /font-size\s*:\s*(\d*\.?\d+)\s*(px|rem)\b/gi;
      let m: RegExpExecArray | null;
      while ((m = declRe.exec(content)) !== null) {
        const val = parseFloat(m[1]);
        const unit = m[2].toLowerCase();
        if ((unit === 'px' && val < 12) || (unit === 'rem' && val < 0.75)) {
          violations.push(`${label}: font-size:${m[1]}${unit}`);
        }
      }
      // Tailwind arbitrary classes
      const twPxRe = /text-\[(\d*\.?\d+)px\]/g;
      while ((m = twPxRe.exec(content)) !== null) {
        if (parseFloat(m[1]) < 12) {
          violations.push(`${label}: ${m[0]}`);
        }
      }
      const twRemRe = /text-\[(\d*\.?\d+)rem\]/g;
      while ((m = twRemRe.exec(content)) !== null) {
        if (parseFloat(m[1]) < 0.75) {
          violations.push(`${label}: ${m[0]}`);
        }
      }
      // JSX style fontSize
      const jsxRe = /fontSize\s*:\s*(?:['"]?)(\d*\.?\d+)(px|rem)?/g;
      while ((m = jsxRe.exec(content)) !== null) {
        const val = parseFloat(m[1]);
        const unit = (m[2] || 'px').toLowerCase();
        if ((unit === 'px' && val < 12) || (unit === 'rem' && val < 0.75)) {
          violations.push(`${label}: fontSize:${m[1]}${unit}`);
        }
      }
      // SVG font-size attribute
      const svgRe = /font-size\s*=\s*["'](\d*\.?\d+)(px|rem)?["']/gi;
      while ((m = svgRe.exec(content)) !== null) {
        const val = parseFloat(m[1]);
        const unit = (m[2] || 'px').toLowerCase();
        if ((unit === 'px' && val < 12) || (unit === 'rem' && val < 0.75)) {
          violations.push(`${label}: font-size="${m[1]}${unit}"`);
        }
      }
    };

    for (const file of listFiles(SRC_DIR, ['.ts', '.tsx', '.css'])) {
      scanCssFontValues(rel(file), fs.readFileSync(file, 'utf8'));
    }

    expect(fs.existsSync(DIST_ASSETS_DIR)).toBe(true);
    const distCssFiles = listFiles(DIST_ASSETS_DIR, ['.css']);
    expect(distCssFiles.length).toBeGreaterThan(0);
    for (const file of distCssFiles) {
      scanCssFontValues(rel(file), fs.readFileSync(file, 'utf8'));
    }

    const staticPages = [
      'index.html',
      'public/about/index.html',
      'public/guide/index.html',
      'public/privacy/index.html',
      'public/terms/index.html',
      'public/og-card.svg',
    ];
    for (const relPath of staticPages) {
      const full = path.join(ROOT, relPath);
      scanCssFontValues(relPath, fs.readFileSync(full, 'utf8'));
    }

    expect(violations).toEqual([]);
  });
});

function listPublicTextAssets(): string[] {
  const publicDir = path.join(ROOT, 'public');
  if (!fs.existsSync(publicDir)) return [];
  const textExts = ['.html', '.txt', '.xml', '.webmanifest', '.svg', '.js'];
  const out: string[] = [];
  const walk = (dir: string) => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (
        textExts.some((ext) => entry.name.toLowerCase().endsWith(ext)) ||
        entry.name === '_headers'
      ) {
        out.push(full);
      }
    }
  };
  walk(publicDir);
  return out;
}

// ============================================================================
// Suite 3: LEGACY_KAGIT_LEAKS = 0 & Banned Technical Remnants = 0
// ============================================================================
describe('Paket P6 — Gate 3: Legacy Brand & Engine Remnant Hygiene (LEGACY_KAGIT_LEAKS = 0)', () => {
  it('keeps "kagit" strictly isolated inside src/platform/legacyStorageMigration.ts (including public/ text assets & sw.js)', () => {
    const leaks: string[] = [];
    const filesToScan = [
      ...listFiles(SRC_DIR, ['.ts', '.tsx', '.css']),
      path.join(ROOT, 'index.html'),
      ...listPublicTextAssets(),
    ];
    for (const file of filesToScan) {
      const r = rel(file);
      if (r === 'src/platform/legacyStorageMigration.ts') continue;
      const lines = fs.readFileSync(file, 'utf8').split(/\r?\n/);
      lines.forEach((line, idx) => {
        if (/kagit/i.test(line)) {
          leaks.push(`${r}:${idx + 1}: ${line.trim()}`);
        }
      });
    }
    expect(leaks).toEqual([]);
  });

  it('removes three, mp4-muxer, KeycapButton, console-well, hardware-led, USE_3D_RIG, 2601, BYOK from src/ and static files', () => {
    const bannedPatterns: readonly RegExp[] = [
      /(?<![\p{L}\p{N}_])three(?![\p{L}\p{N}_])/iu,
      /mp4-muxer/iu,
      /\bKeycapButton\b/,
      /\bconsole-well\b/,
      /\bhardware-led\b/,
      /\bUSE_3D_RIG\b/,
      /(?<![\p{L}\p{N}_])2601(?![\p{L}\p{N}_])/u,
      /\bBYOK\b/,
    ];

    const filesToScan = [
      ...listFiles(SRC_DIR, ['.ts', '.tsx', '.css']),
      ...['index.html', 'public/about/index.html', 'public/guide/index.html', 'public/privacy/index.html', 'public/terms/index.html', 'public/manifest.webmanifest', 'public/llms.txt', 'public/og-card.svg', 'public/sw.js', 'AGENTS.md', 'README.md'].map(
        (p) => path.join(ROOT, p)
      ),
    ];

    const hits: string[] = [];
    for (const file of filesToScan) {
      const lines = fs.readFileSync(file, 'utf8').split(/\r?\n/);
      lines.forEach((line, idx) => {
        for (const pat of bannedPatterns) {
          if (pat.test(line)) {
            hits.push(`${rel(file)}:${idx + 1}: ${pat} => ${line.trim()}`);
          }
        }
      });
    }

    expect(hits).toEqual([]);
  });
});

// ============================================================================
// Suite 4: Static SEO / PWA / HTML / SVG / Docs Jargon Gate
// ============================================================================
describe('Paket P6 — Gate 4: Static SEO/PWA/HTML Jargon Gate (FORBIDDEN_JARGON_MATCHES = 0)', () => {
  it('narrow privacy masking never hides Cloudflare Workers AI, OAuth2, HTML-split tags, IndexedDB, BYOK, or kuklalar', () => {
    const samples = [
      'Cloudflare Workers AI',
      'Cloudflare <strong>Workers AI</strong>',
      'Cloudflare<strong>Workers AI</strong>',
      'Workers<span> </span>AI',
      'Cloudflare <b>Workers</b><span> </span><b>AI</b>',
      'Cloudflare<!-- comment --> Workers AI',
      'Cloudflare</p><p>Workers AI',
      'OAuth2',
      'OAuth<span>2</span>',
      'IndexedDB',
      'BYOK',
      'kuklalar',
      'puppets',
    ];
    for (const bad of samples) {
      const wrapped = `<!-- legal-subprocessor-disclosure-start --><p>${bad}</p><!-- legal-subprocessor-disclosure-end -->`;
      const { segments, markerBlockCount } = extractHtmlVisibleCopy(wrapped, {
        allowPrivacySubprocessorMask: true,
      });
      expect(markerBlockCount).toBe(1);
      const hits = segments.flatMap((s) => findForbiddenCopyMatches(s));
      expect(hits.length, `Expected marker mask NOT to hide "${bad}"`).toBeGreaterThan(0);
    }

    const allowedWrapped =
      '<!-- legal-subprocessor-disclosure-start --><li><strong>Alt-İşleyici:</strong> <strong>Cloudflare</strong> üzerinde çalışır; giriş <strong>OAuth</strong> kullanır.</li><!-- legal-subprocessor-disclosure-end -->';
    const okRes = extractHtmlVisibleCopy(allowedWrapped, { allowPrivacySubprocessorMask: true });
    expect(okRes.markerBlockCount).toBe(1);
    expect(okRes.segments.flatMap((s) => findForbiddenCopyMatches(s))).toEqual([]);
  });

  it('passes findForbiddenCopyMatches() with zero hits across all static SEO/PWA/HTML/SVG files', () => {
    const violations: string[] = [];

    const htmlFiles = [
      { relPath: 'index.html', allowMask: false },
      { relPath: 'public/about/index.html', allowMask: false },
      { relPath: 'public/guide/index.html', allowMask: false },
      { relPath: 'public/privacy/index.html', allowMask: true },
      { relPath: 'public/terms/index.html', allowMask: false },
    ];

    for (const { relPath, allowMask } of htmlFiles) {
      const raw = fs.readFileSync(path.join(ROOT, relPath), 'utf8');
      const { segments, markerBlockCount } = extractHtmlVisibleCopy(raw, {
        allowPrivacySubprocessorMask: allowMask,
      });
      if (allowMask) {
        expect(markerBlockCount).toBeGreaterThanOrEqual(1);
      }
      for (const seg of segments) {
        const hits = findForbiddenCopyMatches(seg);
        if (hits.length > 0) {
          violations.push(`${relPath}: ${hits.join(', ')} in "${seg.slice(0, 140)}"`);
        }
      }
    }

    // manifest.webmanifest
    const manifestRaw = fs.readFileSync(path.join(ROOT, 'public/manifest.webmanifest'), 'utf8');
    const manifest = JSON.parse(manifestRaw) as {
      name: string;
      short_name: string;
      description: string;
      shortcuts: Array<{ name: string; short_name: string; description: string }>;
    };
    const manifestTexts = [
      manifest.name,
      manifest.short_name,
      manifest.description,
      ...manifest.shortcuts.flatMap((s) => [s.name, s.short_name, s.description]),
    ];
    for (const txt of manifestTexts) {
      const hits = findForbiddenCopyMatches(txt);
      if (hits.length > 0) {
        violations.push(`public/manifest.webmanifest: ${hits.join(', ')} in "${txt}"`);
      }
    }

    // llms.txt
    const llmsRaw = fs.readFileSync(path.join(ROOT, 'public/llms.txt'), 'utf8');
    for (const [idx, line] of llmsRaw.split(/\r?\n/).entries()) {
      const hits = findForbiddenCopyMatches(line);
      if (hits.length > 0) {
        violations.push(`public/llms.txt:${idx + 1}: ${hits.join(', ')} in "${line}"`);
      }
    }

    // og-card.svg visible text
    const ogSvgRaw = fs.readFileSync(path.join(ROOT, 'public/og-card.svg'), 'utf8');
    const ogTexts = extractSvgVisibleCopy(ogSvgRaw);
    expect(ogTexts.length).toBeGreaterThan(0);
    for (const txt of ogTexts) {
      const hits = findForbiddenCopyMatches(txt);
      if (hits.length > 0) {
        violations.push(`public/og-card.svg: ${hits.join(', ')} in "${txt}"`);
      }
    }

    expect(violations).toEqual([]);
  });

  it('keeps AGENTS.md and README.md free of legacy 3D/Modal/kagit-studio rules', () => {
    for (const relPath of ['AGENTS.md', 'README.md']) {
      const content = fs.readFileSync(path.join(ROOT, relPath), 'utf8');
      expect(content).not.toMatch(/kagit-studio/i);
      expect(content).not.toMatch(/TRELLIS\.2|QuadriFlow|TripoSG|MV-Adapter|DINOv3|VOXEL_SIZE_HERO_M/i);
      expect(content).not.toMatch(/\.kagit\.zip|7 yaratık|A4 flipbook|soğan zarı/i);
      expect(content).toContain('verify-inktrope-visual.mjs');
      expect(content).toContain('STRATA 2.5D');
    }
  });
});

// ============================================================================
// Suite 5: sw.js, manifest.webmanifest, vercel.json, sitemap.xml & og-card.png
// ============================================================================
describe('Paket P6 — Gate 5: PWA, SEO & Asset Consistency', () => {
  it('configures index.html with Obsidian X-Ray cinema default shell and no inline body style', () => {
    const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
    expect(html).toContain('<html lang="tr" data-theme="cinema">');
    expect(html).toContain('<meta name="theme-color" content="#07070B" />');
    expect(html).toContain('<title>Inktrope — Çizgin Sende Kalsın. Canlanması Bizde.</title>');
    expect(html).toContain('<body>');
    expect(html).not.toMatch(/<body\s+[^>]*style=/i);
    expect(html).not.toContain('#F5F0E6');
    expect(html).not.toContain('#151412');
    expect(html).not.toMatch(/kagit-studio/i);
  });

  it('configures public/sw.js with inktrope-v5-dev, SPA routes, static SEO protection, and zero kagit leaks across public/', () => {
    const sw = fs.readFileSync(path.join(ROOT, 'public/sw.js'), 'utf8');
    expect(sw).toContain("'inktrope-v5-dev'");
    expect(sw).toContain("'/about'");
    expect(sw).toContain("'/guide'");
    expect(sw).toContain("'/privacy'");
    expect(sw).toContain("'/terms'");
    expect(sw).toContain('/cast');
    expect(sw).toContain('/studio/');
    expect(sw).toContain('/s/');
    expect(sw).toContain('url.pathname === \'/api\' || url.pathname.startsWith(\'/api/\')');
    expect(sw).not.toContain('?mode=draw');
    expect(sw).not.toMatch(/kagit/i);

    const publicAssets = listPublicTextAssets();
    expect(publicAssets.length).toBeGreaterThanOrEqual(10);
    for (const assetPath of publicAssets) {
      const raw = fs.readFileSync(assetPath, 'utf8');
      expect(raw, `Legacy "kagit" leak in ${rel(assetPath)}`).not.toMatch(/kagit/i);
    }
  });

  it('configures public/manifest.webmanifest with #07070B colors and 2 clean shortcuts', () => {
    const manifest = JSON.parse(
      fs.readFileSync(path.join(ROOT, 'public/manifest.webmanifest'), 'utf8')
    ) as {
      theme_color: string;
      background_color: string;
      shortcuts: Array<{ name: string; url: string }>;
    };
    expect(manifest.theme_color).toBe('#07070B');
    expect(manifest.background_color).toBe('#07070B');
    expect(manifest.shortcuts.map((s) => s.url)).toEqual(['/?action=upload', '/cast']);
  });

  it('protects og-card.svg and IndexNow txt from SPA fallback rewrite in vercel.json', () => {
    const vercel = JSON.parse(
      fs.readFileSync(path.join(ROOT, 'vercel.json'), 'utf8')
    ) as { rewrites: Array<{ source: string; destination: string }> };
    const spaRewrite = vercel.rewrites.find((r) => r.destination === '/index.html');
    expect(spaRewrite).toBeDefined();
    expect(spaRewrite!.source).toContain('og-card\\.png$');
    expect(spaRewrite!.source).toContain('og-card\\.svg$');
    expect(spaRewrite!.source).toContain('7c9e4b2a1f8d3e6c5a0b9d4f2e8a1c7b\\.txt$');
  });

  it('has valid 1200x630 PNG header in public/og-card.png and 2026-12-26 dates in sitemap.xml', () => {
    const ogBuf = fs.readFileSync(path.join(ROOT, 'public/og-card.png'));
    const hdr = parsePngHeader(ogBuf);
    expect(hdr.validSignature).toBe(true);
    expect(hdr.width).toBe(1200);
    expect(hdr.height).toBe(630);

    const sitemap = fs.readFileSync(path.join(ROOT, 'public/sitemap.xml'), 'utf8');
    const lastmodMatches = sitemap.match(/<lastmod>2026-12-26<\/lastmod>/g) ?? [];
    expect(lastmodMatches.length).toBe(5);
  });
});
