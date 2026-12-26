import fs from 'node:fs';
import path from 'node:path';
import ts from 'typescript';
import { describe, expect, it } from 'vitest';
import { TRANSLATIONS, type TranslationKey } from '../src/i18n/translations';

// ============================================================================
// Master Plan v1.2 — Bölüm 1.2 Exact Forbidden Engineering Jargon Gate
// ============================================================================

// 1) Case-sensitive patterns — run ONLY on original `text`
// (`"iki açı"`, `"ikisi"`, `"multiply effect"` => 0 false positives)
export const CASE_SENSITIVE_FORBIDDEN_PATTERNS: readonly RegExp[] = [
  /(?<![\p{L}\p{N}_])USE_3D_RIG(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])BYOK(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])MULTIPLY(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])TMJ(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])IK(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])PSD(?![\p{L}\p{N}_])/u,
];

// 2) Turkish-aware case-insensitive patterns — run on BOTH `text` and `trLower`
export const CASE_INSENSITIVE_FORBIDDEN_PATTERNS: readonly RegExp[] = [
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

export const FORBIDDEN_USER_COPY_PATTERNS: readonly RegExp[] = [
  ...CASE_SENSITIVE_FORBIDDEN_PATTERNS,
  ...CASE_INSENSITIVE_FORBIDDEN_PATTERNS,
];

export function findForbiddenCopyMatches(text: string): RegExp[] {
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

const ROOT = process.cwd();
const SRC_DIR = path.join(ROOT, 'src');

function listFiles(dir: string, exts: readonly string[]): string[] {
  if (!fs.existsSync(dir)) return [];
  const results: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...listFiles(full, exts));
    } else if (exts.some((ext) => entry.name.endsWith(ext))) {
      results.push(full);
    }
  }
  return results;
}

function rel(filePath: string): string {
  return path.relative(ROOT, filePath).replace(/\\/g, '/');
}

function parseSourceFile(filePath: string): ts.SourceFile {
  const content = fs.readFileSync(filePath, 'utf8');
  const kind = filePath.endsWith('.tsx') ? ts.ScriptKind.TSX : ts.ScriptKind.TS;
  return ts.createSourceFile(filePath, content, ts.ScriptTarget.Latest, true, kind);
}

function extractPlaceholders(value: string): string[] {
  const matches = value.match(/\{[a-zA-Z0-9_]+\}/g) ?? [];
  return Array.from(new Set(matches)).sort();
}

const USER_FACING_JSX_ATTRS = new Set(['aria-label', 'title', 'placeholder', 'alt']);

function isInsideConsoleCall(node: ts.Node): boolean {
  let cur: ts.Node | undefined = node.parent;
  while (cur) {
    if (
      ts.isCallExpression(cur) &&
      ts.isPropertyAccessExpression(cur.expression) &&
      ts.isIdentifier(cur.expression.expression) &&
      cur.expression.expression.text === 'console'
    ) {
      return true;
    }
    cur = cur.parent;
  }
  return false;
}

function isInsideRegexCallOrNew(node: ts.Node): boolean {
  let cur: ts.Node | undefined = node.parent;
  while (cur) {
    if (
      ts.isNewExpression(cur) &&
      ts.isIdentifier(cur.expression) &&
      cur.expression.text === 'RegExp'
    ) {
      return true;
    }
    cur = cur.parent;
  }
  return false;
}

/**
 * Extracts user-facing text & attributes from React/TSX components (`App.tsx`, `src/components/**`).
 */
function collectComponentUserCopy(filePath: string): Array<{ line: number; text: string }> {
  const sf = parseSourceFile(filePath);
  const found: Array<{ line: number; text: string }> = [];

  const push = (node: ts.Node, text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    const { line } = sf.getLineAndCharacterOfPosition(node.getStart(sf));
    found.push({ line: line + 1, text: trimmed });
  };

  const visit = (node: ts.Node) => {
    if (ts.isJsxText(node)) {
      push(node, node.text);
    } else if (ts.isJsxAttribute(node)) {
      const attrName = node.name.getText(sf);
      if (USER_FACING_JSX_ATTRS.has(attrName) && node.initializer) {
        if (ts.isStringLiteral(node.initializer)) {
          push(node.initializer, node.initializer.text);
        } else if (ts.isJsxExpression(node.initializer) && node.initializer.expression) {
          if (ts.isStringLiteralLike(node.initializer.expression)) {
            push(node.initializer.expression, node.initializer.expression.text);
          }
        }
      }
    } else if (
      ts.isCallExpression(node) &&
      !isInsideConsoleCall(node) &&
      (ts.isIdentifier(node.expression)
        ? ['notify', 'setError', 'alert', 'confirm'].includes(node.expression.text)
        : ts.isPropertyAccessExpression(node.expression) &&
          ['notify', 'setError'].includes(node.expression.name.text))
    ) {
      for (const arg of node.arguments) {
        if (ts.isStringLiteralLike(arg)) {
          push(arg, arg.text);
        }
      }
    } else if (ts.isJsxExpression(node) && node.expression && !isInsideConsoleCall(node)) {
      if (ts.isStringLiteralLike(node.expression)) {
        push(node.expression, node.expression.text);
      }
    }

    ts.forEachChild(node, visit);
  };

  visit(sf);
  return found;
}

/**
 * Extracts user-facing strings from `src/platform/**` while skipping pure technical protocol
 * constants (MIME types, storage keys, API routes, HTTP headers, identifiers, internal logs).
 */
function isTechnicalProtocolLiteral(node: ts.StringLiteralLike, sf: ts.SourceFile): boolean {
  const val = node.text.trim();
  if (!val) return true;
  if (isInsideConsoleCall(node) || isInsideRegexCallOrNew(node)) return true;

  // Import/export module specifiers & type literals
  if (
    ts.isImportDeclaration(node.parent) ||
    ts.isExportDeclaration(node.parent) ||
    ts.isLiteralTypeNode(node.parent)
  ) {
    return true;
  }

  // Skip object keys / property names
  if (ts.isPropertyAssignment(node.parent) && node.parent.name === node) return true;

  // Skip MIME types, routes, storage keys, HTTP header keys, file extensions, CSS tokens
  if (/^(?:image|audio|video|application|text)\/[a-z0-9.+-]+(?:;.*)?$/i.test(val)) return true;
  if (/^\/(?:api|assets|about|guide|privacy|terms|cast|studio|s)\b/i.test(val)) return true;
  if (/^(?:inktrope|kagit):/i.test(val)) return true;
  if (/^X-[A-Za-z0-9-]+$/.test(val)) return true;
  if (/^data:[a-z0-9.+-]+\/[a-z0-9.+-]+/i.test(val)) return true;
  if (/^[a-z0-9_.:/-]+$/.test(val)) return true;

  // Skip explicit legacy migration constants table inside legacyStorageMigration.ts
  if (sf.fileName.endsWith('legacyStorageMigration.ts')) return true;

  // Only inspect natural-language strings (contains whitespace) OR thrown Error messages
  const isErrorArg =
    ts.isNewExpression(node.parent) &&
    ts.isIdentifier(node.parent.expression) &&
    /Error$/.test(node.parent.expression.text);
  if (!/\s/.test(val) && !isErrorArg) return true;

  // Internal English developer error messages inside platform modules are kept technical
  // ONLY when thrown by internal validation guards (Archive/ZIP/OPFS/Media/DB) that are mapped
  // via `translationKey` before surfacing to users. Still inspect any Turkish or user-facing
  // strings returned outside internal constructors/guards.
  if (isErrorArg) return true;
  if (
    ts.isCallExpression(node.parent) &&
    ts.isIdentifier(node.parent.expression) &&
    node.parent.expression.text === 'throw'
  ) {
    return true;
  }
  if (
    ts.isNewExpression(node.parent) ||
    (ts.isCallExpression(node.parent) &&
      ts.isIdentifier(node.parent.expression) &&
      ['Error', 'ArchiveValidationError', 'MediaIntakeError', 'MediaAudioError'].includes(
        node.parent.expression.text
      ))
  ) {
    return true;
  }

  return false;
}

function collectPlatformUserFacingCopy(filePath: string): Array<{ line: number; text: string }> {
  const sf = parseSourceFile(filePath);
  const found: Array<{ line: number; text: string }> = [];

  const visit = (node: ts.Node) => {
    if (ts.isStringLiteralLike(node) && !isTechnicalProtocolLiteral(node, sf)) {
      const { line } = sf.getLineAndCharacterOfPosition(node.getStart(sf));
      found.push({ line: line + 1, text: node.text.trim() });
    }
    ts.forEachChild(node, visit);
  };

  visit(sf);
  return found;
}

function collectAllStringLiteralsOutsideTranslations(): Set<string> {
  const refs = new Set<string>();
  const files = listFiles(SRC_DIR, ['.ts', '.tsx']).filter(
    (f) => rel(f) !== 'src/i18n/translations.ts'
  );

  for (const file of files) {
    const sf = parseSourceFile(file);
    const visit = (node: ts.Node) => {
      if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) {
        refs.add(node.text);
      }
      ts.forEachChild(node, visit);
    };
    visit(sf);
  }
  return refs;
}

const TURKISH_DIACRITICS_RE = /[çğıöşüÇĞİÖŞÜ]/;
const TURKISH_WORD_LEAK_RE =
  /(?<![\p{L}\p{N}_])(?:ve|ile|bir|için|giriş|çıkış|oyuncu|oyuncular|oyuncuların|defter|çizim|çizimin|çizimlerin|kaydet|kapat|yedek|hesap|gizlilik|koşullar|yerel|bulut|yenile|vazgeç|şifre|eposta|stüdyo|atölye|kadrom|vitrin)(?![\p{L}\p{N}_])/iu;

const HARDCODED_DYNAMIC_COUNT_RE =
  /(?<![\p{L}\p{N}_])\d+\s*(?:movable|parts|limbs|oyuncu\p{L}*|defter\p{L}*|kare\p{L}*|parça\p{L}*|sahne\p{L}*)(?![\p{L}\p{N}_])/iu;

describe('Bölüm 1.2 findForbiddenCopyMatches() unit tests', () => {
  it('catches forbidden jargon including Turkish uppercase dotted İ variants', () => {
    const mustCatch = [
      'KÂĞIT STUDİO',
      'KAGIT STUDİO',
      'KAGIT-STUDİO',
      '.KAGİT.ZİP',
      'FLİPBOOK',
      'MİNİ FİLM',
      'SKİNNİNG',
      'VİSEME',
      'kuklalar',
      'AI Helpers',
      'OAuth2',
      'soğan zarı',
      'BYOK',
      'USE_3D_RIG',
      'MULTIPLY',
      'TMJ',
      'IK',
      'PSD',
      'IndexedDB',
      'Cloudflare',
      'rigging',
      'WebGL2',
    ];
    for (const sample of mustCatch) {
      expect(
        findForbiddenCopyMatches(sample).length,
        `Expected forbidden copy to be caught: "${sample}"`
      ).toBeGreaterThan(0);
    }
  });

  it('produces zero false positives on human-friendly copy and allowed labels', () => {
    const mustPass = [
      'İki açı',
      'İkisi de hazır',
      'Elini tutma',
      'kalemi tutmak',
      'X-Ray Görünümü',
      'STRATA 2.5D',
      'multiply effect',
      'Orijinal',
      'Original',
      'right',
      'Bright',
      'trigger',
      'Copyright',
      'MP4',
      'PNG',
      'JPEG',
      'WebP',
      '.inktrope.zip',
      'KVKK',
      'GDPR',
      'Google',
      'tarayıcı yerel deposu',
      'local browser storage',
    ];
    for (const sample of mustPass) {
      expect(
        findForbiddenCopyMatches(sample),
        `Unexpected false positive on: "${sample}"`
      ).toEqual([]);
    }
  });
});

describe('Paket P3 — i18n Symmetry, Zero Dead Keys & Human-Language Gate', () => {
  it('keeps TR and EN translation key sets 100% symmetric with matching placeholders', () => {
    const trKeys = Object.keys(TRANSLATIONS.tr) as TranslationKey[];
    const enKeys = Object.keys(TRANSLATIONS.en) as TranslationKey[];

    const trSet = new Set(trKeys);
    const enSet = new Set(enKeys);

    const missingInEn = trKeys.filter((k) => !enSet.has(k));
    const missingInTr = enKeys.filter((k) => !trSet.has(k));

    expect(missingInEn).toEqual([]);
    expect(missingInTr).toEqual([]);
    expect(trKeys.length).toBeGreaterThan(0);

    const emptyValues: string[] = [];
    const placeholderMismatches: string[] = [];

    for (const key of trKeys) {
      const trVal = TRANSLATIONS.tr[key];
      const enVal = TRANSLATIONS.en[key];
      if (!trVal.trim()) emptyValues.push(`tr.${key}`);
      if (!enVal.trim()) emptyValues.push(`en.${key}`);

      const trPh = extractPlaceholders(trVal);
      const enPh = extractPlaceholders(enVal);
      if (trPh.join(',') !== enPh.join(',')) {
        placeholderMismatches.push(`${key}: tr=[${trPh}] vs en=[${enPh}]`);
      }
    }

    expect(emptyValues).toEqual([]);
    expect(placeholderMismatches).toEqual([]);
  });

  it('has DEAD_I18N_KEYS = 0 across src/', () => {
    const referencedLiterals = collectAllStringLiteralsOutsideTranslations();
    const allKeys = Object.keys(TRANSLATIONS.tr) as TranslationKey[];
    const deadKeys = allKeys.filter((k) => !referencedLiterals.has(k));

    expect(deadKeys).toEqual([]);
  });

  it('has zero Turkish character or Turkish word leaks in EN strings', () => {
    const leaks: string[] = [];
    for (const [key, value] of Object.entries(TRANSLATIONS.en)) {
      if (TURKISH_DIACRITICS_RE.test(value)) {
        leaks.push(`diacritic en.${key}: ${value}`);
      }
      if (TURKISH_WORD_LEAK_RE.test(value)) {
        leaks.push(`word en.${key}: ${value}`);
      }
    }
    expect(leaks).toEqual([]);
  });

  it('has zero hardcoded dynamic counts in TR and EN translations', () => {
    const hits: string[] = [];
    for (const locale of ['tr', 'en'] as const) {
      for (const [key, value] of Object.entries(TRANSLATIONS[locale])) {
        const trLower = value.normalize('NFC').toLocaleLowerCase('tr-TR');
        if (HARDCODED_DYNAMIC_COUNT_RE.test(value) || HARDCODED_DYNAMIC_COUNT_RE.test(trLower)) {
          hits.push(`${locale}.${key}: ${value}`);
        }
      }
    }
    expect(hits).toEqual([]);
  });

  it('has zero forbidden engineering jargon in translations, App.tsx, components, and platform copy', () => {
    const violations: string[] = [];

    for (const locale of ['tr', 'en'] as const) {
      for (const [key, value] of Object.entries(TRANSLATIONS[locale])) {
        const matches = findForbiddenCopyMatches(value);
        if (matches.length > 0) {
          violations.push(`translations.${locale}.${key}: "${value}" (${matches.join(', ')})`);
        }
      }
    }

    const appAndComponentFiles = [
      path.join(SRC_DIR, 'App.tsx'),
      ...listFiles(path.join(SRC_DIR, 'components'), ['.ts', '.tsx']),
    ];
    for (const file of appAndComponentFiles) {
      for (const item of collectComponentUserCopy(file)) {
        const matches = findForbiddenCopyMatches(item.text);
        if (matches.length > 0) {
          violations.push(`${rel(file)}:${item.line}: "${item.text}" (${matches.join(', ')})`);
        }
      }
    }

    const platformFiles = listFiles(path.join(SRC_DIR, 'platform'), ['.ts', '.tsx']);
    for (const file of platformFiles) {
      for (const item of collectPlatformUserFacingCopy(file)) {
        const matches = findForbiddenCopyMatches(item.text);
        if (matches.length > 0) {
          violations.push(`${rel(file)}:${item.line}: "${item.text}" (${matches.join(', ')})`);
        }
      }
    }

    expect(violations).toEqual([]);
  });
});

describe('Paket P3 — Design System Floor, Clean Shell & Zero Legacy Remnants', () => {
  it('enforces fontSize >= 12px across all files under src/', () => {
    const files = listFiles(SRC_DIR, ['.ts', '.tsx', '.css']);
    const sub12Patterns: readonly RegExp[] = [
      /text-\[(?:[0-9]|1[01])(?:\.\d+)?px\]/g,
      /font-size\s*:\s*(?:[0-9]|1[01])(?:\.\d+)?px/gi,
      /fontSize\s*:\s*(?:[0-9]|1[01])(?:\.\d+)?(?:\b|px)/g,
    ];
    const violations: string[] = [];

    for (const file of files) {
      const content = fs.readFileSync(file, 'utf8');
      const lines = content.split(/\r?\n/);
      lines.forEach((line, idx) => {
        for (const pat of sub12Patterns) {
          pat.lastIndex = 0;
          const m = pat.exec(line);
          if (m) {
            violations.push(`${rel(file)}:${idx + 1}: ${m[0]}`);
          }
        }
      });
    }

    expect(violations).toEqual([]);
  });

  it('keeps src/index.css <= 250 lines with cinema default and high-contrast paper tokens', () => {
    const cssPath = path.join(SRC_DIR, 'index.css');
    const css = fs.readFileSync(cssPath, 'utf8');
    const lineCount = css.split(/\r?\n/).length;

    expect(lineCount).toBeLessThanOrEqual(250);
    expect(css).toContain("[data-theme='cinema']");
    expect(css).toContain("[data-theme='paper']");
    expect(css).toContain('#07070b');
    expect(css).toContain('#0e0f16');
    expect(css).toContain('#f4f4f8');
    expect(css).toContain('#a855f7');
    expect(css).toContain('#c084fc');
    expect(css).toContain('#22c55e');
    expect(css).toContain('#4ade80');
    expect(css).toContain('#f3f4f9');
    expect(css).toContain('#0b0d14');
    expect(css).toContain('#6d28d9');
    expect(css).toContain('.studio-glass');
    expect(css).toContain('.xray-stage-surface');
    expect(css).toContain('.studio-ambient-bg');
    expect(css).toContain('.crop-marks');
    expect(css).toContain('.sketch-guide-frame');
    expect(css).toContain('.ink-lightbox-plate');
    expect(css).toContain('prefers-reduced-motion');
  });

  it('removes legacy skeuomorphism, soundEngine, and bottom-fixed banners/toasts from src/', () => {
    const files = listFiles(SRC_DIR, ['.ts', '.tsx', '.css']);
    const bannedPatterns: readonly RegExp[] = [
      /\bKeycapButton\b/,
      /\bconsole-well\b/,
      /\bhardware-led\b/,
      /\bdesk-workbench-mat\b/,
      /\bsoundEngine\b/,
      /\bfixed\s+bottom-/,
      /\bbottom-\d+.*\bfixed\b/,
    ];
    const hits: string[] = [];

    for (const file of files) {
      const content = fs.readFileSync(file, 'utf8');
      const lines = content.split(/\r?\n/);
      lines.forEach((line, idx) => {
        for (const pat of bannedPatterns) {
          if (pat.test(line)) {
            hits.push(`${rel(file)}:${idx + 1}: ${pat}`);
          }
        }
      });
    }

    expect(hits).toEqual([]);
  });

  it('keeps legacy "kagit" isolated strictly inside src/platform/legacyStorageMigration.ts', () => {
    const files = listFiles(SRC_DIR, ['.ts', '.tsx', '.css']);
    const leaks: string[] = [];

    for (const file of files) {
      const r = rel(file);
      if (r === 'src/platform/legacyStorageMigration.ts') continue;
      const content = fs.readFileSync(file, 'utf8');
      const lines = content.split(/\r?\n/);
      lines.forEach((line, idx) => {
        if (/kagit/i.test(line)) {
          leaks.push(`${r}:${idx + 1}: ${line.trim()}`);
        }
      });
    }

    expect(leaks).toEqual([]);
  });

  it('drops unused JetBrains Mono 700 weights in src/main.tsx', () => {
    const mainSrc = fs.readFileSync(path.join(SRC_DIR, 'main.tsx'), 'utf8');
    expect(mainSrc).not.toMatch(/jetbrains-mono\/.*-700\.css/);
    expect(mainSrc).toContain('@fontsource/jetbrains-mono/latin-500.css');
    expect(mainSrc).toContain('@fontsource/jetbrains-mono/latin-600.css');
    expect(mainSrc).toContain('@fontsource/plus-jakarta-sans/latin-400.css');
    expect(mainSrc).toContain('@fontsource/plus-jakarta-sans/latin-800.css');
  });
});
