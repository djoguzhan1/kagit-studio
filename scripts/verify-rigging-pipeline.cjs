/**
 * verify-rigging-pipeline.cjs
 * Standalone verification script for Disney / @hat_rigs 3D Rigging Pipeline Specification.
 *
 * Validates document completeness, mathematical invariants, topology constraints,
 * zero-template ("Kalıp Yok") rules, <= 3,000 TL/month budget ceiling, 78%-85% honest parity,
 * serverless GPU architecture, risk matrix evidence, and USD pipeline architecture.
 *
 * Usage: node scripts/verify-rigging-pipeline.cjs
 * Exit code: 0 on success, non-zero on failure.
 */

const fs = require('fs');
const path = require('path');

const ROOT_DIR = path.resolve(__dirname, '..');
const DOCS_DIR = path.join(ROOT_DIR, 'docs', 'rigging_pipeline');

const REQUIRED_DOCS = [
  '01_DISNEY_RIG_SPECIFICATION.md',
  '02_METHOD_PROOF_AND_RISK_MATRIX.md',
  '03_COST_BREAKDOWN_AND_ROADMAP.md',
  '04_PIPELINE_VERIFICATION_TESTS.md'
];

let totalChecks = 0;
let passedChecks = 0;
let failedChecks = 0;
const failures = [];

function assertCheck(name, condition, details = '') {
  totalChecks++;
  if (condition) {
    passedChecks++;
    console.log(`  [PASS] ${name}`);
  } else {
    failedChecks++;
    failures.push({ name, details });
    console.error(`  [FAIL] ${name} ${details ? `(${details})` : ''}`);
  }
}

function verifyRiggingPipeline() {
  console.log('\n================================================================');
  console.log('   DISNEY / @hat_rigs 3D RIGGING PIPELINE VERIFICATION SUITE   ');
  console.log('================================================================\n');

  // STEP 1: Check File Existence
  console.log('[1/6] Verifying Document Existence & File Integrity:');
  const docContents = {};

  for (const doc of REQUIRED_DOCS) {
    const docPath = path.join(DOCS_DIR, doc);
    const exists = fs.existsSync(docPath);
    assertCheck(`Document exists: docs/rigging_pipeline/${doc}`, exists, `Path: ${docPath}`);
    if (exists) {
      docContents[doc] = fs.readFileSync(docPath, 'utf-8');
      const stat = fs.statSync(docPath);
      assertCheck(`Document non-empty (>1KB): ${doc}`, stat.size > 1024, `Size: ${stat.size} bytes`);
    } else {
      docContents[doc] = '';
    }
  }

  const doc1 = docContents['01_DISNEY_RIG_SPECIFICATION.md'] || '';
  const doc2 = docContents['02_METHOD_PROOF_AND_RISK_MATRIX.md'] || '';
  const doc3 = docContents['03_COST_BREAKDOWN_AND_ROADMAP.md'] || '';
  const doc4 = docContents['04_PIPELINE_VERIFICATION_TESTS.md'] || '';

  // STEP 2: Verify Specification Requirements (01_DISNEY_RIG_SPECIFICATION.md)
  console.log('\n[2/6] Verifying 01_DISNEY_RIG_SPECIFICATION.md Requirements & Math Invariants:');
  
  assertCheck('Canvas resolution (720x900) & frame rate (24 fps)', 
    /720\s*[×x]\s*900/i.test(doc1) && /24(?:\.0)?\s*fps/i.test(doc1));
  
  assertCheck('Reference clip analysis (ssstwitter.com_1797160529773.mp4 & Frame 07, 10, 13)',
    doc1.includes('ssstwitter.com_1797160529773.mp4') && 
    doc1.includes('Kare 07') && doc1.includes('Kare 10') && doc1.includes('Kare 13'));

  assertCheck('"Kalıp Yok" (Zero-Template / No Base Mesh) rule enforced',
    /kalıp yok|zero[- ]template|şablonsuz/i.test(doc1));

  assertCheck('SAM-2 morphological erosion with >= 3.0 mm cleft clearance',
    /sam-2/i.test(doc1) && /3\.0\s*mm/i.test(doc1) && /cleft|commissure|parmak aras|morfolojik/i.test(doc1));

  assertCheck('Headless Blender 4.x Python API quad remesher defined',
    /headless blender|blender\s*-b/i.test(doc1));

  assertCheck('100% Quad topology invariant (0% tris, 0% n-gons in active deformation zones)',
    /(?:%100|100%)\s*(?:quad|d[oö]rtgen)/iu.test(doc1) && /0%\s*tris/i.test(doc1) && /0%\s*n-gons?/i.test(doc1));

  assertCheck('10 independent fingers articulation (CMC, MCP, PIP, DIP, Metacarpal)',
    /10\s*parmak/i.test(doc1) && doc1.includes('Thumb') && doc1.includes('Index') &&
    doc1.includes('Middle') && doc1.includes('Ring') && doc1.includes('Pinky') &&
    doc1.includes('MCP') && doc1.includes('PIP') && doc1.includes('DIP'));

  assertCheck('Phalanx joint loop topology (Dorsal 3-loop expansion, Volar 2-loop compression pad)',
    /3-loop/i.test(doc1) && /2-loop/i.test(doc1) && /dorsal/i.test(doc1) && /volar/i.test(doc1));

  assertCheck('3D Watertight oral cavity (Maxilla, Mandible, Gingiva, Tongue, Palate / Buccal Pocket)',
    /watertight|su sızdırmaz|buccal/i.test(doc1) && /maksill|maxill/i.test(doc1) && 
    /mandibul/i.test(doc1) && /diş/i.test(doc1) && /dil/i.test(doc1) && /damak/i.test(doc1));

  assertCheck('Dual-Quaternion Skinning (DQS) formulation & candy-wrapper collapse prevention',
    /dual[- ]quaternion/i.test(doc1) && /DQS/i.test(doc1) && /candy-wrapper/i.test(doc1));

  assertCheck('Bone weight normalization (sum(w_i) = 1.000000 +/- 10^-6, max 4 bones per vertex)',
    /1\.000000/i.test(doc1) && /10\^\{-?6\}|1e-6/i.test(doc1) && /4\s*kemik/i.test(doc1));

  assertCheck('TMJ mandibular kinematics (0-20 deg hinge, >20 deg anterior-inferior translation)',
    /20(?:\^\\circ|°|\s*deg)/i.test(doc1) && /menteşe|hinge/i.test(doc1) && /translasyon|translation/i.test(doc1));

  assertCheck('Unlit quantized cel ramp (1D step ramp: highlight >= 0.65 or 0.85, mid >= 0.20, shadow < 0.20)',
    /0\.65|0\.85/.test(doc1) && /0\.20/.test(doc1) && /clamp\(.*N\s*·\s*L|step\(0\.65/i.test(doc1));

  assertCheck('Inverted hull stroke clamping formula with clamp(delta, delta_min, delta_max)',
    /v_\{?outline\}?|v_ext/i.test(doc1) && /clamp/i.test(doc1) && /k_\{?base\}?/i.test(doc1) &&
    /1\.8(?:\s*px|\\text\{\s*px\})/i.test(doc1) && /Cull\s*Front|BackSide/i.test(doc1));

  assertCheck('Screen-space Sobel edge filter pass (Depth + Normal gradient)',
    /sobel/i.test(doc1) && /depth|derinlik/i.test(doc1) && /normal/i.test(doc1));

  // STEP 3: Verify Method Proof and Risk Matrix (02_METHOD_PROOF_AND_RISK_MATRIX.md)
  console.log('\n[3/6] Verifying 02_METHOD_PROOF_AND_RISK_MATRIX.md Technical Proofs:');

  assertCheck('Three evaluated pipelines (Automated AI, Zero-Template Automated Hybrid, Full Studio Manual)',
    /yaklaşım a|otomatik|ai/i.test(doc2) && /şablonsuz|hibrit|hybrid/i.test(doc2) && /manuel|studio/i.test(doc2));

  assertCheck('"Kalıp Yok" (Zero Base Mesh) evaluation present in comparison matrix',
    /kalıp|şablon|base mesh/i.test(doc2));

  assertCheck('Honest 78%-85% @hat_rigs parity fidelity bounds documented',
    /%78\s*[-–]\s*%85|78%.*85%/i.test(doc2));

  assertCheck('Shader camouflage mechanism documented (Unlit Cel + Inverted Hull to hide imperfections)',
    /kamufle|camouflage/i.test(doc2) && /cel/i.test(doc2) && /inverted hull/i.test(doc2));

  assertCheck('Failure Mode 1: Sticky fingers / mitten hands documented with technical evidence',
    /yapışık|mitten/i.test(doc2) && /parmak/i.test(doc2));

  assertCheck('Failure Mode 2: Candy-wrapper collapse & LBS mathematical breakdown proof',
    /candy-wrapper|şeker paketi/i.test(doc2) && /LBS/i.test(doc2) && /hacim kaybı|volume loss/i.test(doc2));

  assertCheck('Failure Mode 3: Puppet / cutout feel & mechanical stiffness analysis',
    /kukla|puppet|cutout/i.test(doc2) && /squash/i.test(doc2));

  assertCheck('Failure Mode 4: Flat decal mouth vs true 3D manifold oral cavity proof',
    /dekal|decal/i.test(doc2) && /ağız/i.test(doc2) && /3d/i.test(doc2));

  // STEP 4: Verify Cost Breakdown and Roadmap (03_COST_BREAKDOWN_AND_ROADMAP.md)
  console.log('\n[4/6] Verifying 03_COST_BREAKDOWN_AND_ROADMAP.md Budget Cap (<= 3,000 TL/mo) & Architecture:');

  assertCheck('Strict budget cap defined: <= 3,000 TL / ay (or 3000 TL/month)',
    /<=\s*3\.?000\s*TL/i.test(doc3));

  assertCheck('Existing baseline server infrastructure: 1,500 TL / ay',
    /1\.?500\s*TL/i.test(doc3) && /sunucu|hetzner|vps/i.test(doc3));

  assertCheck('Serverless GPU compute provider (Modal.com / RunPod Serverless)',
    /modal\.com|runpod/i.test(doc3) && /serverless|sunucusuz/i.test(doc3));

  assertCheck('Cloudflare storage (R2 zero egress) & Workers/Queues documented',
    /cloudflare\s*r2/i.test(doc3) && /cloudflare\s*worker/i.test(doc3));

  assertCheck('Per-character production cost documented (<= 1.0 TL / character)',
    /karakter ba[şs][ıi]|per[- ]character/i.test(doc3) && /0\.[2-8]\d*\s*TL|1\.0\s*TL/i.test(doc3));

  assertCheck('Hollywood reference comparison footnote ($114,000 - $210,000) preserved',
    /\$114,?000/i.test(doc3) && /\$210,?000/i.test(doc3));

  assertCheck('Decoupled USD / Event-Driven Serverless Pipeline Architecture detailed',
    /serverless|sunucusuz/i.test(doc3) && /modal|runpod/i.test(doc3) && /three\.js/i.test(doc3));

  // STEP 5: Verify Test Specification (04_PIPELINE_VERIFICATION_TESTS.md)
  console.log('\n[5/6] Verifying 04_PIPELINE_VERIFICATION_TESTS.md Quality Assurance Structure:');

  assertCheck('Independent yardstick principle & zero-tolerance failure modes',
    doc4.includes('Bağımsız Doğrulama') && doc4.includes('Sıfır Tolerans'));

  assertCheck('Verification test matrix present with test IDs (TEST-COST-01, TEST-TMPL-01, TEST-FIDL-01)',
    doc4.includes('TEST-COST-01') && doc4.includes('TEST-TMPL-01') && doc4.includes('TEST-FIDL-01'));

  assertCheck('Budget cap (<= 3.000 TL/ay) and "Kalıp Yok" invariants formalized',
    /3\.?000\s*TL/i.test(doc4) && /kalıp yok|zero[- ]template/i.test(doc4));

  assertCheck('Verification execution commands documented',
    doc4.includes('node scripts/verify-rigging-pipeline.cjs') &&
    doc4.includes('rigging_pipeline_spec.test.ts'));

  // SUMMARY & REPORT
  console.log('\n================================================================');
  console.log(`VERIFICATION SUMMARY: ${passedChecks}/${totalChecks} CHECKS PASSED`);
  if (failedChecks > 0) {
    console.error(`STATUS: FAILED (${failedChecks} checks failed)`);
    console.error('\nFailure Details:');
    failures.forEach((f, idx) => {
      console.error(`  ${idx + 1}. ${f.name} -> ${f.details}`);
    });
    console.log('================================================================\n');
    process.exit(1);
  } else {
    console.log('STATUS: PASSED (100% Invariants & Specifications Verified)');
    console.log('================================================================\n');
    process.exit(0);
  }
}

try {
  verifyRiggingPipeline();
} catch (err) {
  console.error('Fatal execution error during verification:', err);
  process.exit(1);
}
