/* Ask and Hypothesize results in a real browser (run by tests/test_ui_playwright.py).

   At 1280 px and at 390 px, with results staged through page.route (so the check does not depend
   on the fixture corpus):
   - Ask with a quoted answer and Hypothesize with five ranked cards: the page never scrolls
     sideways;
   - Ask on a phone: the answer comes before the trust panel, the one-line trust summary under the
     heading is shown and leads to the panel (focus on it); on a desktop the panel sits beside the
     answer and the summary is hidden;
   - each hypothesis card shows at most 3 supporting papers until its 'N more' is opened, and the
     hidden ones take no tab stop;
   - an empty submit on either screen puts the message under the field (aria-invalid), with no
     error box and no request;
   - a goal whose best passage is off-topic gets one 'Possibly off-topic' notice that carries the
     count shortfall (no separate 'Weak match'), and the status line counts it as a warning;
   - a /health that reports a titles-only corpus and no model turns Hypothesize into the
     'Not available on this copy' panel; Enter sends nothing and the status says what is needed,
     the keyboard hint is hidden, and the panel's link opens Ask with the goal filled in;
   - on a phone (390 px) the Ask form comes before the demo notice and the examples, with the Ask
     button on screen at first paint; at 390x700, with the page scrolled to its end, a submitted
     question brings its result heading into the upper part of the view (45 px to 60% down, below
     the sticky nav strip), with a mouse and with a touch screen.
   Fails (exit 1) on any of these or on an uncaught page error. Base URL: AISCI_UI_URL. Needs the
   `playwright` package on NODE_PATH. */
'use strict';
const { chromium } = require('playwright');

const BASE = process.env.AISCI_UI_URL;
const problems = [];
function check(cond, msg) { if (!cond) problems.push(msg); }
const json = (body) => ({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });

const TITLE = 'Leakage-controlled benchmarking reveals generalization limits of deep learning for protein-ligand binding affinity prediction';
const SOURCES = [1, 2, 3].map((i) => ({ marker: `P${i}`, citation: `${TITLE} ${i}, 2024 [2401.0000${i}]`, title: `${TITLE} ${i}`,
  year: 2024, url: `https://arxiv.org/abs/2401.0000${i}`, relevance: 8 - i, cited: i < 3,
  passage: `Sentence ${i} from the abstract of paper ${i}. A second sentence that the answer does not use` }));
const ANSWER = { question: 'What limits protein-ligand binding affinity prediction?', writer: 'extractive-stub',
  answer: 'Sentence 1 from the abstract of paper 1 [P1]. Sentence 2 from the abstract of paper 2 [P2].',
  grounding: 1, confidence: 1, claims: 2, unverified: [], verifier: 'stub', degraded: false, relevance_unverified: false,
  relevance_marginal: false, relevance_weak: true, top_relevance: 7, relevance_method: 'word-overlap', sources: SOURCES };
const HYPS = { goal: 'Improve binding affinity prediction', requested: 5, writer: 'extractive-stub', generator: 'extractive',
  degraded: false, empty_reason: '',
  hypotheses: [0, 1, 2, 3, 4].map((i) => ({
    statement: `Test whether the finding "Finding number ${i} about pockets and ligands" [2401.0000${i}] can advance: Improve binding affinity prediction`,
    score: 0.7 - i / 20, novelty: 0.45, feasibility: 1, kind: 'association', rationale: 'Pairs the goal with a passage.',
    supporting: Array.from({ length: 6 }, (_, j) => ({ key: `2401.1000${j}`, title: `${TITLE} (${j})`, year: 2020 + j, url: `https://arxiv.org/abs/2401.1000${j}` })) })) };

const OFF_TOPIC = { ...HYPS, goal: 'Bake a better chocolate cake', relevance_weak: true, top_relevance: 5, relevance_method: 'word-overlap',
  hypotheses: HYPS.hypotheses.slice(0, 1) };

async function wide(page, where) {
  const w = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, view: document.documentElement.clientWidth }));
  check(w.scroll <= w.view, `${where}: page is ${w.scroll} px wide in a ${w.view} px viewport`);
}

async function main() {
  if (!BASE) throw new Error('AISCI_UI_URL is not set');
  const browser = await chromium.launch();
  try {
    for (const vw of [1280, 390]) {
      const page = await browser.newPage({ viewport: { width: vw, height: 844 } });
      page.setDefaultTimeout(30000);
      page.on('pageerror', (e) => problems.push(`page error (${vw}): ${e.message}`));
      let posts = 0;
      await page.route('**/ask', (r) => {
        if (r.request().method() !== 'POST') return r.continue();
        posts += 1;
        return r.fulfill(json(ANSWER));
      });
      await page.route('**/hypothesize', (r) => {
        if (r.request().method() !== 'POST') return r.continue();
        posts += 1;
        return r.fulfill(json(HYPS));
      });

      // ---- Ask: empty submit, then a result
      await page.goto(BASE + '/#ask');
      let scr = page.locator('[data-screen="ask"]');
      await scr.locator('h1').waitFor();
      await scr.locator('button[type=submit]').click();
      await scr.locator('.field-error').waitFor();
      check(await scr.locator('textarea[name=question]').getAttribute('aria-invalid') === 'true', `Ask ${vw}: no aria-invalid on an empty submit`);
      check(await scr.locator('.error').count() === 0 && posts === 0, `Ask ${vw}: an empty submit showed an error box or was sent`);
      await scr.locator('textarea[name=question]').fill(ANSWER.question);
      await scr.locator('button[type=submit]').click();
      await scr.locator('h2.result-head').waitFor();
      await wide(page, `Ask at ${vw} px`);
      const geo = await page.evaluate(() => {
        const s = document.querySelector('[data-screen="ask"]');
        const box = (sel) => { const n = s.querySelector(sel); const r = n && n.getBoundingClientRect(); return r && { top: r.top, left: r.left, h: r.height }; };
        return { answer: box('.answer'), trust: box('aside.trust'), line: box('.trust-line') };
      });
      check(geo.answer && geo.trust, `Ask ${vw}: answer or trust panel missing`);
      if (vw === 390) {
        check(geo.answer.top < geo.trust.top, `Ask 390: the trust panel comes before the answer ${JSON.stringify(geo)}`);
        check(geo.line && geo.line.h > 0, 'Ask 390: no trust summary line under the heading');
        await scr.locator('.trust-line button').click();
        const focused = await page.evaluate(() => document.activeElement && document.activeElement.id);
        check(focused === 'trust-panel', `Ask 390: the trust line did not lead to the panel (focus on ${focused})`);
      } else {
        check(Math.abs(geo.answer.top - geo.trust.top) < 80 && geo.trust.left > geo.answer.left, `Ask 1280: the panel is not beside the answer ${JSON.stringify(geo)}`);
        check(!geo.line || geo.line.h === 0, 'Ask 1280: the trust summary line shows beside the panel');
      }

      // ---- Hypothesize: empty submit, then five ranked cards
      await page.goto(BASE + '/#hypothesize');
      scr = page.locator('[data-screen="hypothesize"]');
      await scr.locator('h1').waitFor();
      await scr.locator('button[type=submit]').click();
      await scr.locator('.field-error').waitFor();
      check(await scr.locator('textarea[name=goal]').getAttribute('aria-invalid') === 'true', `Hypothesize ${vw}: no aria-invalid on an empty submit`);
      check(await scr.locator('.error').count() === 0 && posts === 1, `Hypothesize ${vw}: an empty submit showed an error box or was sent`);
      await scr.locator('textarea[name=goal]').fill(HYPS.goal);
      await scr.locator('button[type=submit]').click();
      await scr.locator('.hyp-card').first().waitFor();
      await wide(page, `Hypothesize at ${vw} px`);
      const cards = await page.evaluate(() => [...document.querySelectorAll('[data-screen="hypothesize"] .hyp-card')].map((c) => ({
        visible: [...c.querySelectorAll('.refs a')].filter((a) => a.checkVisibility()).length,
        left: Math.round(c.getBoundingClientRect().left) })));
      check(cards.length === 5, `Hypothesize ${vw}: ${cards.length} cards`);
      check(cards.every((c) => c.visible <= 3), `Hypothesize ${vw}: more than 3 supporting links visible ${JSON.stringify(cards)}`);
      check(new Set(cards.map((c) => c.left)).size === 1, `Hypothesize ${vw}: the cards are not one column ${JSON.stringify(cards)}`);
      // Tab from the third visible link goes to 'N more', not into the hidden ones.
      const first = scr.locator('.hyp-card').first();
      await first.locator('.support > ul.refs a').last().focus();
      await page.keyboard.press('Tab');
      const next = await page.evaluate(() => document.activeElement && document.activeElement.textContent);
      check(next === '3 more', `Hypothesize ${vw}: Tab after the third link went to ${JSON.stringify(next)}`);
      await first.locator('details.refs-more > summary').click();
      const opened = await first.locator('.refs a').evaluateAll((as) => as.filter((a) => a.checkVisibility()).length);
      check(opened === 6, `Hypothesize ${vw}: ${opened} links visible after opening '3 more'`);
      await wide(page, `Hypothesize at ${vw} px, references opened`);

      // ---- Hypothesize: an off-topic goal with fewer hypotheses than asked for
      await page.unroute('**/hypothesize');
      await page.route('**/hypothesize', (r) => (r.request().method() === 'POST' ? r.fulfill(json(OFF_TOPIC)) : r.continue()));
      await scr.locator('textarea[name=goal]').fill(OFF_TOPIC.goal);
      await scr.locator('button[type=submit]').click();
      await scr.locator('.off-topic').waitFor();
      const off = await page.evaluate(() => {
        const s = document.querySelector('[data-screen="hypothesize"]');
        return { notes: s.querySelectorAll('.hyp-result .warning.warn').length, weak: s.querySelectorAll('.weak-match').length,
          text: s.querySelector('.off-topic').textContent, status: s.querySelector('[role="status"]').textContent };
      });
      check(off.notes === 1 && off.weak === 0, `Hypothesize ${vw}: off-topic and shortfall are not one notice ${JSON.stringify(off)}`);
      check(/^Possibly off-topic/.test(off.text) && off.text.includes('Only 1 of 5 requested'), `Hypothesize ${vw}: off-topic notice text ${off.text}`);
      check(off.status === '1 hypothesis ready, 1 warning', `Hypothesize ${vw}: status ${JSON.stringify(off.status)}`);

      // ---- Hypothesize on a titles-only copy with no model
      await page.route('**/health', async (r) => {
        const res = await r.fetch();
        const body = await res.json();
        body.privacy = { ...(body.privacy || {}), llm: 'stub' };
        body.corpus = { ...(body.corpus || {}), titles_only: true };
        await r.fulfill({ response: res, body: JSON.stringify(body) });
      });
      await page.goto(BASE + '/#hypothesize');
      await page.reload();                       // a hash change alone does not load /health again
      scr = page.locator('[data-screen="hypothesize"]');
      await scr.locator('.unavailable').waitFor();
      const before = posts;
      await scr.locator('textarea[name=goal]').fill(HYPS.goal);
      await scr.locator('textarea[name=goal]').press('Enter');
      await page.waitForTimeout(300);
      check(posts === before, `Hypothesize ${vw}: a goal was sent on the titles-only copy`);
      check(await scr.locator('button[type=submit]').getAttribute('aria-disabled') === 'true', `Hypothesize ${vw}: Generate is not aria-disabled`);
      check(await page.evaluate(() => document.activeElement && document.activeElement.id) === 'hyp-unavailable',
        `Hypothesize ${vw}: Enter did not point at the panel`);
      check(await scr.locator('[role="status"]').textContent() === 'Needs abstracts or a language model.', `Hypothesize ${vw}: status on the titles-only copy`);
      check(!(await scr.locator('.kbd-hint').isVisible()), `Hypothesize ${vw}: the keyboard hint shows under a disabled form`);
      await wide(page, `Hypothesize at ${vw} px, titles-only panel`);
      await scr.locator('.unavailable a.button').click();
      await page.waitForFunction(() => location.hash === '#ask');
      const q = await page.locator('[data-screen="ask"] textarea[name=question]').inputValue();
      check(q === HYPS.goal, `Hypothesize ${vw}: 'Search titles for this goal in Ask' filled ${JSON.stringify(q)}`);
      await page.close();
    }

    // ---- Phones: the Ask form first, and a result revealed from the bottom of the page, with a
    // fine pointer and with a touch screen (whose taller progress row shrinks as the result lands)
    for (const touch of [false, true]) {
      const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: touch, isMobile: touch });
      const page = await ctx.newPage();
      const how = touch ? 'touch' : 'mouse';
      page.setDefaultTimeout(30000);
      page.on('pageerror', (e) => problems.push(`page error (phone, ${how}): ${e.message}`));
      await page.route('**/ask', (r) => (r.request().method() === 'POST' ? r.fulfill(json(ANSWER)) : r.continue()));
      await page.goto(BASE + '/#ask');
      const scr = page.locator('[data-screen="ask"]');
      await scr.locator('.demo-notice').waitFor();
      const first = await page.evaluate(() => {
        const top = document.querySelector('[data-screen="ask"] .ask-top');
        const b = top.querySelector('button[type=submit]').getBoundingClientRect();
        return { form: top.firstElementChild.tagName, bottom: b.bottom, vh: innerHeight };
      });
      check(first.form === 'FORM', `Ask 390 (${how}): the form is not first above the notice (${first.form})`);
      check(first.bottom <= first.vh, `Ask 390x844 (${how}): the Ask button is below the fold (${JSON.stringify(first)})`);
      await page.setViewportSize({ width: 390, height: 700 });
      await scr.locator('textarea[name=question]').fill(ANSWER.question);
      await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight));
      await page.evaluate(() => document.querySelector('[data-screen="ask"] form').requestSubmit());
      await scr.locator('h2.result-head').waitFor();
      await page.waitForTimeout(1000);                 // the smooth scroll
      const head = await page.evaluate(() => ({ top: document.querySelector('[data-screen="ask"] h2.result-head').getBoundingClientRect().top,
        strip: document.querySelector('.nav-list').getBoundingClientRect().bottom, vh: innerHeight }));
      check(head.top >= 45 && head.top >= head.strip && head.top <= head.vh * 0.6,
        `Ask 390x700 (${how}): submitted from the page end, the result heading is at ${Math.round(head.top)} px (nav strip ends at ${Math.round(head.strip)})`);
      await ctx.close();
    }
  } finally {
    await browser.close();
  }
  if (problems.length) {
    console.error(problems.join('\n'));
    process.exit(1);
  }
}
main().catch((err) => {
  console.error(err && err.stack ? err.stack : err);
  if (problems.length) console.error(problems.join('\n'));
  process.exit(2);
});
