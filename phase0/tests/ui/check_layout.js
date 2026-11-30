/* Page width with long content, in a real browser (run by tests/test_ui_playwright.py).

   The page must never scroll sideways: only a table may scroll inside its own box. With answers
   staged through page.route (so the check does not depend on the fixture corpus), at 1280 px and
   at 390 px:
   - Ask and Hypothesize with a 3,300-character request that has no spaces (the echoed heading
     wraps, or is cut);
   - Hypothesize cards whose supporting-paper chips have long titles;
   - Library hits with long category labels and a long unbroken query;
   - Knowledge with a ledger row (its visually hidden 'details' header sits in the table) and a
     review chip with an 80-character reviewer name;
   - the header at 390 px while the corpus index is being built stays compact.
   Fails (exit 1) when document.documentElement.scrollWidth exceeds the viewport width, or on an
   uncaught page error. Base URL: AISCI_UI_URL. Needs the `playwright` package on NODE_PATH. */
'use strict';

const { chromium } = require('playwright');

const BASE = process.env.AISCI_UI_URL;
const problems = [];
function check(cond, msg) { if (!cond) problems.push(msg); }

const LONG = 'Whatlimitstheaccuracyofsurrogates'.repeat(100);
const TITLE = 'Leakage-controlled benchmarking reveals generalization limits of deep learning for protein-ligand binding affinity prediction';
const LONG_CAT = 'Domain Applications (bio, chem, materials, physics, math, climate)';
const json = (body, status = 200) => ({ status, contentType: 'application/json', body: JSON.stringify(body) });

const ANSWER = { question: LONG, answer: 'A finding [P1].', writer: 'extractive-stub', grounding: 1, claims: 1,
  verifier: 'stub', relevance_method: 'word-overlap', top_relevance: 6, relevance_weak: true,
  sources: [{ marker: 'P1', citation: TITLE, url: '', relevance: 6, cited: true, title: TITLE, passage: TITLE }] };
const HYPS = { goal: LONG, requested: 2, writer: 'extractive-stub', generator: 'extractive', degraded: false, empty_reason: '',
  hypotheses: [0, 1].map((i) => ({ statement: `Test whether the finding "${TITLE}" [2401.0000${i}] can advance: ${LONG.slice(0, 200)}`,
    score: 0.5 + i / 10, novelty: 0.4, feasibility: 0.6, kind: 'association', rationale: 'r',
    supporting: [{ key: `2401.0000${i}`, title: TITLE, year: 2025, url: '' }, { key: '2401.00009', title: TITLE + ' and more', year: 2024, url: '' }] })) };
const HITS = { query: LONG.slice(0, 400), no_match: false, hits: [0, 1, 2].map((i) => ({ title: `${TITLE} ${i}`, year: 2025, key: `k${i}`,
  snippet: TITLE, categories: ['11_domain', '19_discovery'], category_labels: [LONG_CAT, 'Scientific Discovery with ML (laws, equations, causality)'] })) };
const ENTRY = { id: 'h:000000000001', statement: 'CCO > CCN on quality in chemistry', status: 'promoted', p: 0.001, holdout_p: 0.01,
  effect: 0.2, round: 3, op: 'domain', domain: 'chemistry', claim: null, oracle: null, n: 6, design_hash: 'd', parent: null,
  notes: [], supporting: [], created: 1767268800, bh_significant: true };
const LEDGER = { counts: { promoted: 1, total: 1 }, entries: [ENTRY], lessons_items: {}, fdr: {} };
const REVIEWS = { latest: { [ENTRY.id]: { entry_id: ENTRY.id, decision: 'rejected', note: '', ts: 1767268800,
  reviewer: 'A Reviewer With A Fairly Long Name That Goes On And On For Eighty Characters Total' } }, awaiting_review: 0 };

async function width(page) {
  return page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, view: document.documentElement.clientWidth }));
}

async function main() {
  if (!BASE) throw new Error('AISCI_UI_URL is not set');
  const browser = await chromium.launch();
  try {
    for (const vw of [1280, 390]) {
      const page = await browser.newPage({ viewport: { width: vw, height: 844 } });
      page.setDefaultTimeout(30000);
      page.on('pageerror', (e) => problems.push(`page error (${vw}): ${e.message}`));
      await page.route('**/ask', (r) => (r.request().method() === 'POST' ? r.fulfill(json(ANSWER)) : r.continue()));
      await page.route('**/hypothesize', (r) => (r.request().method() === 'POST' ? r.fulfill(json(HYPS)) : r.continue()));
      await page.route('**/corpus/search**', (r) => r.fulfill(json(HITS)));
      await page.route('**/ledger', (r) => r.fulfill(json(LEDGER)));
      await page.route('**/reviews', (r) => r.fulfill(json(REVIEWS)));
      const wide = async (where) => {
        const w = await width(page);
        check(w.scroll <= w.view, `${where} at ${vw} px: page is ${w.scroll} px wide in a ${w.view} px viewport`);
      };

      await page.goto(BASE + '/#ask');
      let scr = page.locator('[data-screen="ask"]');
      await scr.locator('textarea[name=question]').fill(LONG);
      await scr.locator('button[type=submit]').click();
      await scr.locator('h2.result-head').waitFor();
      await wide('Ask, 3,300-character question');

      await page.goto(BASE + '/#hypothesize');
      scr = page.locator('[data-screen="hypothesize"]');
      await scr.locator('textarea[name=goal]').fill(LONG);
      await scr.locator('button[type=submit]').click();
      await scr.locator('.card').first().waitFor();
      await wide('Hypothesize, long goal and long supporting titles');
      const overflow = await page.evaluate(() => [...document.querySelectorAll('[data-screen="hypothesize"] .card .chip')]
        .filter((c) => c.getBoundingClientRect().right > c.closest('.card').getBoundingClientRect().right + 1).length);
      check(overflow === 0, `Hypothesize at ${vw} px: ${overflow} chips stick out of their card`);

      await page.goto(BASE + '/#library');
      scr = page.locator('[data-screen="library"]');
      await scr.locator('input[name=q]').fill(LONG.slice(0, 400));
      await scr.locator('button[type=submit]').click();
      await scr.locator('.hit').first().waitFor();
      await wide('Library, long query and long category labels');

      await page.goto(BASE + '/#knowledge/promoted');
      scr = page.locator('[data-screen="knowledge"]');
      await scr.locator('tr[data-id]').first().waitFor();
      await scr.locator('.review .chip').waitFor();
      await wide('Knowledge ledger with a long reviewer name');
      if (vw === 1280) {
        const details = await page.evaluate(() => {
          const b = document.querySelector('[data-screen="knowledge"] button[data-details]');
          const wrap = b.closest('.table-wrap').getBoundingClientRect();
          return b.getBoundingClientRect().right <= wrap.right + 1;
        });
        check(details, 'Knowledge at 1280 px: the Details button is pushed out of the table box');
      }
      await page.close();
    }

    // The header at 390 px during the first-start index build.
    const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
    await page.route('**/health', (r) => r.fulfill(json({ ok: false, status: 'indexing', stage: 'embedding', done: 24000, total: 67708 }, 503)));
    await page.route('**/corpus/stats', (r) => r.fulfill(json({ detail: 'indexing' }, 503)));
    await page.goto(BASE + '/#library');
    await page.locator('#first-start').waitFor();
    const h = await page.evaluate(() => Math.round(document.querySelector('nav.side').getBoundingClientRect().height));
    check(h <= 300, `header at 390 px while indexing is ${h} px tall`);
    await page.close();
  } finally {
    await browser.close();
  }
  if (problems.length) {
    console.log(problems.join('\n'));
    process.exit(1);
  }
  console.log('layout: no sideways page scroll with long content at 1280 and 390 px');
}

main().catch((e) => {
  console.log([...problems, e && e.stack ? e.stack : String(e)].join('\n'));
  process.exit(2);
});
