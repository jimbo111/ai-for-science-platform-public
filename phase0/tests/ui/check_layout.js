/* Page width with long content, in a real browser (run by tests/test_ui_playwright.py).

   The page must never scroll sideways: only a table may scroll inside its own box. With answers
   staged through page.route (so the check does not depend on the fixture corpus), at 1280 px and
   at 390 px:
   - Ask and Hypothesize with a 3,300-character request that has no spaces (the echoed heading
     wraps, or is cut);
   - Hypothesize cards whose supporting papers have long titles;
   - Library hits with long category labels and a long unbroken query;
   - Knowledge with a ledger row (its visually hidden 'details' header sits in the table) and a
     review chip with an 80-character reviewer name;
   - the header at 390 px while the corpus index is being built stays compact.
   The shell on both sides of its 960 px breakpoint (961: sidebar; 959 and 768: top bar) and at 320,
   360 and 390 px: no sideways page scroll, the nav strip scrolls inside itself with every link
   reachable (scrolled into view and clickable), the strip stays at the top while the page
   scrolls, and the top bar (brand, status and strip) is at most 120 px tall at 390 px and 105 px
   at 320 px; in the top bar the status chip stays on one line, inside its box and at least 8 px
   clear of the brand. The strip is not masked (a mask let the page show through its ends): its edge fades
   are overlays that start from the strip's own opaque colour. With a coarse pointer at 390 px the
   marker of a quoted source has a 44 px target and the supporting papers on a hypothesis card are
   at least 44 px apart. The Library
   with the longest category label as its active filter at 390 px: no sideways scroll and the
   filter's Remove button inside the viewport. Research with a finished job (staged) whose promoted
   claims have long SMILES, at 390 px: no sideways scroll, the promoted table stacks into labelled
   rows, and every p, held-out p and effect cell is inside the viewport; at 1280 px it is a table
   that fits its box.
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

async function wideAt(page, vw, where) {
  const w = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, view: document.documentElement.clientWidth }));
  check(w.scroll <= w.view, `${where} at ${vw} px: page is ${w.scroll} px wide in a ${w.view} px viewport`);
}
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
      const overflow = await page.evaluate(() => [...document.querySelectorAll('[data-screen="hypothesize"] .card .refs li')]
        .filter((c) => c.getBoundingClientRect().right > c.closest('.card').getBoundingClientRect().right + 1).length);
      check(overflow === 0, `Hypothesize at ${vw} px: ${overflow} supporting papers stick out of their card`);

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

    // The shell around its 960 px breakpoint and on narrow phones.
    for (const vw of [961, 959, 768, 390, 360, 320]) {
      const page = await browser.newPage({ viewport: { width: vw, height: 700 } });
      page.setDefaultTimeout(30000);
      page.on('pageerror', (e) => problems.push(`page error (${vw}): ${e.message}`));
      await page.goto(BASE + '/#ask');
      await page.locator('[data-screen="ask"] h1').waitFor();
      await page.waitForFunction(() => !/connecting/.test(document.querySelector('#status-chip').textContent));
      const shell = await page.evaluate(() => {
        const side = document.querySelector('nav.side');
        const list = document.querySelector('.nav-list');
        return { display: getComputedStyle(side).display, sw: document.documentElement.scrollWidth, view: document.documentElement.clientWidth,
          listRight: list.getBoundingClientRect().right, listScroll: list.scrollWidth > list.clientWidth,
          barBottom: Math.round(list.getBoundingClientRect().bottom) };
      });
      check(shell.sw <= shell.view, `shell at ${vw} px: page is ${shell.sw} px wide in a ${shell.view} px viewport`);
      if (vw > 960) {
        check(shell.display !== 'contents', `${vw} px: the sidebar is not shown`);
        await page.close();
        continue;
      }
      check(shell.display === 'contents', `${vw} px: the top bar is not in use (nav.side display ${shell.display})`);
      check(shell.listRight <= vw + 1, `${vw} px: the nav strip sticks out of the viewport (${shell.listRight})`);
      if (vw === 390) check(shell.barBottom <= 120, `top bar at 390 px is ${shell.barBottom} px tall`);
      if (vw === 320) check(shell.barBottom <= 105, `top bar at 320 px is ${shell.barBottom} px tall`);
      // the status chip: on one line, inside its own box and clear of the brand's text
      const head = await page.evaluate(() => {
        const r = document.createRange();
        r.selectNodeContents(document.querySelector('.brand-name'));
        const chip = document.querySelector('#status-chip').getBoundingClientRect();
        const box = document.querySelector('.status').getBoundingClientRect();
        return { brandEnd: r.getBoundingClientRect().right, chipLeft: chip.left, chipRight: chip.right, chipH: chip.height, boxLeft: box.left, boxRight: box.right };
      });
      check(head.chipLeft - head.brandEnd >= 8, `${vw} px: the status chip is ${Math.round(head.chipLeft - head.brandEnd)} px from the brand`);
      check(head.chipLeft >= head.boxLeft - 0.5 && head.chipRight <= head.boxRight + 0.5, `${vw} px: the status chip overflows its box ${JSON.stringify(head)}`);
      check(head.chipH <= 32, `${vw} px: the status chip wraps (${Math.round(head.chipH)} px tall)`);
      // the strip's ends: no mask, and each fade shown starts from the strip's opaque background
      const ends = await page.evaluate(() => {
        const l = document.querySelector('.nav-list');
        const cs = getComputedStyle(l);
        const side = (pseudo) => { const p = getComputedStyle(l, pseudo); return { display: p.display, image: p.backgroundImage }; };
        return { mask: cs.maskImage || cs.webkitMaskImage || 'none', bg: cs.backgroundColor, overflow: l.dataset.overflow || '',
          before: side('::before'), after: side('::after') };
      });
      check(ends.mask === 'none', `${vw} px: the nav strip is masked (${ends.mask})`);
      check(/^rgb\(/.test(ends.bg), `${vw} px: the nav strip background is not opaque (${ends.bg})`);
      for (const [name, p, shown] of [['start', ends.before, /start|both/.test(ends.overflow)], ['end', ends.after, /end|both/.test(ends.overflow)]]) {
        check((p.display !== 'none') === shown, `${vw} px: the ${name} fade is ${p.display} with data-overflow '${ends.overflow}'`);
        if (shown) check(p.image.includes(`gradient(to ${name === 'start' ? 'right' : 'left'}, ${ends.bg}`), `${vw} px: the ${name} fade does not start from the strip colour: ${p.image}`);
      }
      // every link reachable: each one clicked from the strip routes to its screen and ends up inside the viewport
      for (const route of ['about', 'knowledge', 'library', 'research', 'hypothesize', 'ask']) {
        await page.click(`.nav-list a[data-route="${route}"]`);
        await page.locator(`[data-screen="${route}"] h1`).waitFor({ state: 'visible' });
        const r = await page.evaluate((key) => {
          const b = document.querySelector(`.nav-list a[data-route="${key}"]`).getBoundingClientRect();
          return { left: b.left, right: b.right, sw: document.documentElement.scrollWidth };
        }, route);
        check(r.left >= -1 && r.right <= vw + 1, `${vw} px: the current link #${route} is outside the viewport (${Math.round(r.left)}..${Math.round(r.right)})`);
        check(r.sw <= vw, `${vw} px: #${route} scrolls the page sideways (${r.sw})`);
      }
      // the strip stays at the top of the viewport once the page is scrolled
      await page.click('.nav-list a[data-route="library"]');
      await page.locator('[data-screen="library"] .bars').first().waitFor();
      await page.evaluate(() => window.scrollTo(0, 600));
      const top = await page.evaluate(() => Math.round(document.querySelector('.nav-list').getBoundingClientRect().top));
      check(top === 0, `${vw} px: the nav strip does not stick to the top when the page scrolls (top ${top})`);
      await page.close();
    }

    // The Library at 390 px with the longest category label as the active filter.
    {
      const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
      page.setDefaultTimeout(30000);
      page.on('pageerror', (e) => problems.push(`page error (library filter): ${e.message}`));
      const stats = { papers: 3, chunks: 6, with_abstract: 3, recent_2025: 1, years: [{ year: 2025, count: 3 }], sources: [{ source: 'arxiv', count: 3 }],
        categories: [{ id: '11_domain', label: LONG_CAT, count: 3 }, { id: '19_discovery', label: 'Discovery', count: 1 }] };
      await page.route('**/corpus/stats', (r) => r.fulfill(json(stats)));
      await page.route('**/corpus/search**', (r) => r.fulfill(json(HITS)));
      await page.goto(BASE + '/#library');
      const scr = page.locator('[data-screen="library"]');
      await scr.locator('button[data-category="11_domain"]').waitFor();
      await scr.locator('input[name=q]').fill('surrogate models');
      await scr.locator('button[data-category="11_domain"]').click();
      await scr.locator('.filter .chip').waitFor();
      await scr.locator('.hit').first().waitFor();
      await wideAt(page, 390, 'Library with the longest category filter');
      const remove = await page.evaluate(() => {
        const b = document.querySelector('[data-screen="library"] .filter .chip button').getBoundingClientRect();
        return { left: b.left, right: b.right };
      });
      check(remove.left >= 0 && remove.right <= 390, `Library at 390 px: the filter's Remove button is outside the viewport (${Math.round(remove.left)}..${Math.round(remove.right)})`);
      await page.close();
    }

    // Research: a finished job with long claims; the promoted table stacks on a phone.
    for (const vw of [390, 1280]) {
      const page = await browser.newPage({ viewport: { width: vw, height: 844 } });
      page.setDefaultTimeout(30000);
      page.on('pageerror', (e) => problems.push(`page error (research ${vw}): ${e.message}`));
      const smiles = 'CC(C)Cc1ccc(C(C)C(=O)O)cc1'.repeat(3);
      const claim = { arms: [smiles], controls: ['CC(=O)Oc1ccccc1C(=O)O'], objective: 'quality', domain: 'chemistry', replicates: null,
        arm_labels: ['ibuprofen'], control_labels: ['aspirin'] };
      const oracle = (kind) => ({ name: kind, kind, label: kind, assumed: false });
      const promoted = [0, 1, 2].map((i) => ({ statement: 's', claim, p: 0.001 * (i + 1), holdout_p: 0.0004, effect: 0.21, round: 1, run_round: 1,
        domain: i ? 'chemistry' : 'biology', oracle: oracle(i ? 'placeholder' : 'heuristic') }));
      const now = Date.now() / 1000;
      const job = { id: 'lay01', kind: 'research', status: 'done', created: now - 30, started: now - 20, finished: now - 1,
        params: { goal: LONG.slice(0, 300), rounds: 2, q: 0.1, domains: null, budget_evaluations: 2000, budget_seconds: 600, literature: true },
        result: { goal: LONG.slice(0, 300), gate: 'pending-human-review', stopped_reason: 'rounds', rounds_run: 2, tested: 12, evaluations: 300,
          promoted, caveats: [], fdr: { method: 'Benjamini-Hochberg', q: 0.1, family_size: 12, holdout_alpha: 0.05 },
          coverage: [{ domain: 'chemistry', objective: 'quality', tested: 8, promoted: 2, waiting: 3 },
            { domain: 'biology', objective: 'hydrophobicity', tested: 4, promoted: 1, waiting: 9 }],
          literature: { proposed: 3, untestable: 1 },
          ledger: { counts: { total: 40, designed: 12, tested: 12, unsupported: 6, supported: 1, refuted: 2, promoted: 3, untestable: 1 } } } };
      await page.route(/\/jobs$/, (r) => r.fulfill(json([job])));
      await page.route(/\/jobs\/lay01$/, (r) => r.fulfill(json(job)));
      await page.goto(BASE + '/#research/lay01');
      const scr = page.locator('[data-screen="research"]');
      await scr.locator('.promoted-table').waitFor();
      await wideAt(page, vw, 'Research with a finished job');
      const t = await page.evaluate(() => {
        const wrap = document.querySelector('[data-screen="research"] .promoted-table');
        const cells = [...wrap.querySelectorAll('td')].filter((td) => /^(p|Held-out p|Effect)/.test(td.dataset.label));
        const rects = cells.map((td) => td.getBoundingClientRect());
        return { stacked: getComputedStyle(wrap.querySelector('tr')).display === 'block', n: cells.length,
          outside: rects.filter((r) => r.left < 0 || r.right > window.innerWidth).length,
          overflow: wrap.scrollWidth - wrap.clientWidth };
      });
      check(t.n === 9 && t.outside === 0, `Research at ${vw} px: ${t.outside} of ${t.n} p / held-out p / effect cells outside the viewport`);
      if (vw === 390) check(t.stacked && t.overflow <= 0, `Research at 390 px: the promoted table does not stack (${JSON.stringify(t)})`);
      else check(!t.stacked && t.overflow <= 0, `Research at 1280 px: the promoted table is stacked or scrolls (${JSON.stringify(t)})`);
      await page.close();
    }

    // Touch targets on a coarse pointer at 390 px: a quoted source's marker and the supporting papers.
    {
      const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });
      const page = await ctx.newPage();
      page.setDefaultTimeout(30000);
      page.on('pageerror', (e) => problems.push(`page error (touch): ${e.message}`));
      const quoted = { ...ANSWER, question: 'Q', answer: 'A finding from the abstract [P1].',
        sources: [{ marker: 'P1', citation: TITLE, url: '', relevance: 6, cited: true, title: TITLE, year: 2024, passage: 'A finding from the abstract. More.' }] };
      const hyps = { ...HYPS, goal: 'G', hypotheses: HYPS.hypotheses.map((h) => ({ ...h, supporting: [0, 1, 2].map((j) => ({ key: `2401.0001${j}`, title: `Short ${j}`, year: 2024, url: '' })) })) };
      await page.route('**/ask', (r) => (r.request().method() === 'POST' ? r.fulfill(json(quoted)) : r.continue()));
      await page.route('**/hypothesize', (r) => (r.request().method() === 'POST' ? r.fulfill(json(hyps)) : r.continue()));
      await page.goto(BASE + '/#ask');
      const coarse = await page.evaluate(() => matchMedia('(pointer: coarse)').matches);
      check(coarse, 'touch context: (pointer: coarse) does not match');
      let scr = page.locator('[data-screen="ask"]');
      await scr.locator('textarea[name=question]').fill('Q');
      await scr.locator('button[type=submit]').click();
      const marker = scr.locator('.quote-head .marker');
      await marker.waitFor();
      await marker.scrollIntoViewIfNeeded();
      const hit = await page.evaluate(() => {
        const m = document.querySelector('[data-screen="ask"] .quote-head .marker');
        const r = m.getBoundingClientRect();
        const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
        return [[0, -21], [0, 21], [-21, 0], [21, 0]].map(([dx, dy]) => m.contains(document.elementFromPoint(cx + dx, cy + dy)));
      });
      check(hit.every(Boolean), `touch at 390 px: the quoted source's marker has no 44 px target (${hit})`);
      await page.goto(BASE + '/#hypothesize');
      scr = page.locator('[data-screen="hypothesize"]');
      await scr.locator('textarea[name=goal]').fill('G');
      await scr.locator('button[type=submit]').click();
      await scr.locator('.hyp-card').first().waitFor();
      const pitch = await page.evaluate(() => {
        const tops = [...document.querySelectorAll('[data-screen="hypothesize"] .hyp-card')][0].querySelectorAll('.support > ul.refs a');
        const t = [...tops].map((a) => a.getBoundingClientRect().top);
        return t.slice(1).map((v, i) => Math.round(v - t[i]));
      });
      check(pitch.length === 2 && pitch.every((d) => d >= 44), `touch at 390 px: supporting papers are ${pitch} px apart`);
      await ctx.close();
    }

    // The header at 390 px during the first-start index build.
    const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
    await page.route('**/health', (r) => r.fulfill(json({ ok: false, status: 'indexing', stage: 'embedding', done: 24000, total: 67708 }, 503)));
    await page.route('**/corpus/stats', (r) => r.fulfill(json({ detail: 'indexing' }, 503)));
    await page.goto(BASE + '/#library');
    await page.locator('#first-start').waitFor();
    // nav.side is display: contents on the top bar: the header ends at the bottom of the nav strip.
    const h = await page.evaluate(() => Math.round(document.querySelector('.nav-list').getBoundingClientRect().bottom + window.scrollY));
    check(h <= 200, `header at 390 px while indexing is ${h} px tall`);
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
