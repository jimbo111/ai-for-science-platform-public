/* The Library and About screens in a real browser (run by tests/test_ui_playwright.py).

   At 390 px and 1280 px, with the corpus statistics and search results staged through
   page.route (so the check does not depend on the 3-paper fixture corpus):
   - Library: the corpus summary has separator dots at 1280 px and none in its two-column grid
     at 390 px; no sideways page scroll before a search, after a search, and with the category of
     the longest label chosen in the category select; the select, the pressed category bar and
     the filter chip agree; 'Show 10 more' asks for 20 papers, adds the hits, moves focus to the
     11th hit, and at 30 the cap line replaces the button; the overview folds into a closed
     'Corpus overview' disclosure while results show; hits without a query word are marked
     (li.hit-unmatched, a 'no query words' tag) in place and counted in the help line.
   - Library browse (a category bar with an empty query, at 390 px on a touch screen and at
     1280 px): the request has no q, the heading reads 'Newest 10 of 25 papers in <label>', focus
     is on that heading (not the query field), no rank numbers; 'Show 10 more' pages by offset
     (10, 20) to 'All 25 papers' and then is gone. On the touch screen a hit tag is at least 32 px
     tall with a 44 px touch area and a 12 px gap between rows of tags.
   - Library with the server unreachable before the statistics load: one muted empty box (no
     second error box), and the overview loads once the server is back.
   - About (from the fixture server): the components table has three columns and no inner
     scroll at 390 px (its scrollWidth equals its clientWidth); the Data section is present. With
     20 activity rows staged: at 390 px each row is time and event on one line with the summary
     under it at full width, the rows after the eighth are hidden behind a 13 px 'Show 12 more'
     that shows them; at 1280 px it is a table with its header and every row, and no button.
   Fails (exit 1) on a failed check or an uncaught page error. Base URL: AISCI_UI_URL. Needs the
   `playwright` package on NODE_PATH. */
'use strict';

const { chromium } = require('playwright');

const BASE = process.env.AISCI_UI_URL;
const problems = [];
const check = (cond, msg) => { if (!cond) problems.push(msg); };
const json = (body, status = 200) => ({ status, contentType: 'application/json', body: JSON.stringify(body) });

const LONG_CAT = 'Domain Applications (bio, chem, materials, physics, math, climate)';
const CATS = [{ id: '08_domain', label: LONG_CAT, count: 2217 },
  ...Array.from({ length: 15 }, (_, i) => ({ id: `${20 + i}_c`, label: `Category number ${i}`, count: 2000 - i * 10 }))];
const STATS = { papers: 67708, chunks: 191492, with_abstract: 67086, recent_2025: 40594,
  years: Array.from({ length: 40 }, (_, i) => ({ year: 1987 + i, count: i < 25 ? 3 : 100 * (i - 24) })),
  sources: [{ source: 'arxiv', count: 41825 }, { source: 'pubmed', count: 13470 }], categories: CATS };
const hit = (i) => ({ title: `A paper about surrogate models, number ${i}`, year: 2025, venue: 'arXiv (cs.LG)', key: `2501.${String(10000 + i)}`,
  url: `https://arxiv.org/abs/2501.${10000 + i}`, authors: 'A. One, B. Two, C. Three et al.', score: 0.03 - i / 10000,
  snippet: 'Surrogate models stand in for an expensive simulator while a search proposes the next candidates to test',
  categories: ['08_domain', '20_c'], category_labels: [LONG_CAT, 'Category number 0'], matched: i % 3 !== 1 });
const page_ = (k) => ({ query: 'surrogate models', no_match: false, filter_exhausted: false, hits: Array.from({ length: k }, (_, i) => hit(i)) });

async function wide(page, where) {
  const w = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, view: document.documentElement.clientWidth }));
  check(w.scroll <= w.view, `${where}: page is ${w.scroll} px wide in a ${w.view} px viewport`);
}

async function library(browser, vw) {
  const page = await browser.newPage({ viewport: { width: vw, height: 900 } });
  page.setDefaultTimeout(30000);
  page.on('pageerror', (e) => problems.push(`page error (library ${vw}): ${e.message}`));
  const asked = [];
  await page.route('**/corpus/stats', (r) => r.fulfill(json(STATS)));
  await page.route('**/corpus/search**', (r) => {
    const k = Number(new URL(r.request().url()).searchParams.get('k'));
    asked.push(new URL(r.request().url()).search);
    return r.fulfill(json(page_(k)));
  });
  await page.goto(BASE + '/#library');
  const scr = page.locator('[data-screen="library"]');
  await scr.locator('ul.bars button[data-category]').first().waitFor();
  const at = `Library at ${vw} px`;
  await wide(page, `${at}, before a search`);
  check((await scr.locator('.corpus-summary').textContent()).startsWith('67,708 papers'), `${at}: the summary line does not start with the paper count`);
  check(await scr.locator('input[name=k]').count() === 0, `${at}: the form still has a result-count field`);
  const dots = await page.evaluate(() => [...document.querySelectorAll('[data-screen="library"] .corpus-summary > span')]
    .filter((s) => !['none', 'normal', ''].includes(getComputedStyle(s, '::after').content)).length);
  if (vw <= 760) check(dots === 0, `${at}: ${dots} summary items still show a separator dot in the two-column grid`);
  else check(dots > 0, `${at}: the summary line shows no separator dots`);

  await scr.locator('input[name=q]').fill('surrogate models');
  await scr.locator('input[name=q]').press('Enter');
  await scr.locator('li.hit').first().waitFor();
  await wide(page, `${at}, after a search`);
  check(await scr.locator('li.hit').count() === 10, `${at}: ${await scr.locator('li.hit').count()} hits, expected 10`);
  check(await scr.locator('details.library-browse.details-box:not([open]) > summary', { hasText: 'Corpus overview' }).count() === 1, `${at}: the overview is not folded into a closed 'Corpus overview' while results show`);
  check((await scr.locator('.library-results h2').textContent()) === 'Top 10 papers for “surrogate models”', `${at}: heading ${await scr.locator('.library-results h2').textContent()}`);
  // hits 1, 4 and 7 (0-based) hold no query word: marked where they are, counted in the help line
  const off = await page.evaluate(() => [...document.querySelectorAll('[data-screen="library"] li.hit')]
    .map((li, i) => (li.classList.contains('hit-unmatched') && li.querySelector('.hit-meta .tag-unmatched') ? i : -1)).filter((i) => i >= 0));
  check(off.join() === '1,4,7', `${at}: unmatched hits marked at ${off}, expected 1,4,7`);
  check(await scr.locator('text=7 of 10 contain your query words. The rest are nearest by embedding only.').count() === 1, `${at}: no matched-count help line`);

  // Show 10 more: 20 hits, focus on the 11th; then 30 and the cap line.
  await scr.locator('button.more-hits').click();
  await page.waitForFunction(() => document.querySelectorAll('[data-screen="library"] li.hit').length === 20);
  const focus = await page.evaluate(() => {
    const li = document.activeElement && document.activeElement.closest('li.hit');
    return [...document.querySelectorAll('[data-screen="library"] li.hit')].indexOf(li);
  });
  check(focus === 10, `${at}: after 'Show 10 more' focus is on hit ${focus}, expected 10 (the first new one)`);
  await scr.locator('button.more-hits').click();
  await page.waitForFunction(() => document.querySelectorAll('[data-screen="library"] li.hit').length === 30);
  check(await scr.locator('button.more-hits').count() === 0, `${at}: 'Show 10 more' is still offered at 30`);
  check(await scr.locator('text=Showing the 30 closest papers.').count() === 1, `${at}: no cap line at 30`);
  check(asked.slice(0, 3).map((q) => new URLSearchParams(q).get('k')).join() === '10,20,30', `${at}: searches asked ${asked}`);
  await wide(page, `${at}, 30 hits`);

  // The longest category from the select: bars and chip follow, the page stays inside.
  await scr.locator('select[name=category]').selectOption('08_domain');
  await scr.locator('.filter .chip').waitFor();
  await page.waitForFunction(() => /in Domain Applications/.test(document.querySelector('[data-screen="library"] .library-results h2').textContent));
  const synced = await page.evaluate(() => ({
    bar: document.querySelector('[data-screen="library"] ul.bars button[data-category="08_domain"]').getAttribute('aria-pressed'),
    chip: document.querySelector('[data-screen="library"] .filter .chip').textContent,
    k: null,
  }));
  check(synced.bar === 'true', `${at}: the bar of the chosen category is not pressed`);
  check(synced.chip.startsWith(`Category: ${LONG_CAT}`), `${at}: chip ${synced.chip}`);
  check(new URLSearchParams(asked[asked.length - 1]).get('category') === '08_domain', `${at}: the select did not filter (${asked[asked.length - 1]})`);
  await wide(page, `${at}, with the longest category chosen`);
  const remove = await page.evaluate(() => {
    const b = document.querySelector('[data-screen="library"] .filter .chip button').getBoundingClientRect();
    return [b.left, b.right];
  });
  check(remove[0] >= 0 && remove[1] <= vw, `${at}: the chip's Remove button is outside the viewport (${remove})`);
  // Removing the filter: focus on the query, the select back to all categories.
  await scr.locator('.filter .chip button').click();
  check(await page.evaluate(() => document.activeElement && document.activeElement.name) === 'q', `${at}: removing the filter did not focus the query`);
  check(await scr.locator('select[name=category]').inputValue() === '', `${at}: the select still names a category`);
  await page.close();
}

const browseHit = (i) => ({ ...hit(i), title: `Paper ${i} in the category`, score: null, relevance: null, matched: true });
async function browse(browser, vw) {
  const touch = vw <= 400;
  const ctx = await browser.newContext({ viewport: { width: vw, height: 900 }, hasTouch: touch });
  const page = await ctx.newPage();
  page.setDefaultTimeout(30000);
  page.on('pageerror', (e) => problems.push(`page error (browse ${vw}): ${e.message}`));
  const asked = [];
  await page.route('**/corpus/stats', (r) => r.fulfill(json(STATS)));
  await page.route('**/corpus/search**', (r) => {
    const sp = new URL(r.request().url()).searchParams;
    asked.push(sp);
    const offset = Number(sp.get('offset') || 0);
    const n = Math.max(0, Math.min(Number(sp.get('k')), 25 - offset));
    return r.fulfill(json({ query: '', browse: true, total: 25, no_match: false, filter_exhausted: false,
      hits: Array.from({ length: n }, (_, i) => browseHit(offset + i)) }));
  });
  await page.goto(BASE + '/#library');
  const scr = page.locator('[data-screen="library"]');
  const at = `Library browse at ${vw} px`;
  await scr.locator('ul.bars button[data-category="08_domain"]').click();
  await scr.locator('li.hit').first().waitFor();
  const h2 = () => scr.locator('.library-results h2').textContent();
  check(await h2() === `Newest 10 of 25 papers in ${LONG_CAT}`, `${at}: heading ${await h2()}`);
  check(!asked[0].has('q') && asked[0].get('category') === '08_domain', `${at}: the browse asked ${asked[0]}`);
  const focus = await page.evaluate(() => document.activeElement && document.activeElement.tagName);
  check(focus === 'H2', `${at}: focus is on ${focus}, not the results heading`);
  check(await scr.locator('li.hit .hit-rank').count() === 0, `${at}: a browse shows rank numbers`);
  check(await scr.locator('text=Newest first. Type a query to rank these by match.').count() === 1, `${at}: no browse help line`);
  await wide(page, `${at}, first page`);
  if (touch) {
    const t = await page.evaluate(() => {
      const tag = document.querySelector('[data-screen="library"] li.hit button.tag');
      const after = getComputedStyle(tag, '::after');
      return { coarse: matchMedia('(pointer: coarse)').matches, h: tag.getBoundingClientRect().height,
        reach: parseFloat(after.top) * -1 + parseFloat(after.bottom) * -1, gap: parseFloat(getComputedStyle(tag.parentNode).rowGap) };
    });
    check(t.coarse, `${at}: the touch context is not a coarse pointer`);
    check(t.h >= 32, `${at}: a hit tag is ${t.h} px tall, expected 32`);
    check(t.h + t.reach >= 44, `${at}: a hit tag's touch area is ${t.h + t.reach} px, expected 44`);
    check(t.gap >= 12, `${at}: rows of hit tags are ${t.gap} px apart, expected 12`);
  }
  await scr.locator('button.more-hits').click();
  await page.waitForFunction(() => document.querySelectorAll('[data-screen="library"] li.hit').length === 20);
  check(await h2() === `Newest 20 of 25 papers in ${LONG_CAT}`, `${at}: heading after one more ${await h2()}`);
  check(await scr.locator('button.more-hits').textContent() === 'Show 5 more', `${at}: the last more button says ${await scr.locator('button.more-hits').textContent()}`);
  await scr.locator('button.more-hits').click();
  await page.waitForFunction(() => document.querySelectorAll('[data-screen="library"] li.hit').length === 25);
  check(await h2() === `All 25 papers in ${LONG_CAT}`, `${at}: heading at the end ${await h2()}`);
  check(await scr.locator('button.more-hits').count() === 0, `${at}: 'Show more' offered after the last paper`);
  check(asked.map((a) => a.get('offset') || '0').join() === '0,10,20', `${at}: offsets asked ${asked.map((a) => a.get('offset'))}`);
  await wide(page, `${at}, every paper`);
  await ctx.close();
}

async function unreachable(browser) {
  const page = await browser.newPage({ viewport: { width: 390, height: 900 } });
  page.setDefaultTimeout(30000);
  page.on('pageerror', (e) => problems.push(`page error (unreachable): ${e.message}`));
  let down = true;
  await page.route('**/corpus/stats', (r) => (down ? r.abort() : r.fulfill(json(STATS))));
  await page.goto(BASE + '/#library');
  const scr = page.locator('[data-screen="library"]');
  await scr.locator('.library-overview .empty').waitFor();
  check(/when the server is back/.test(await scr.locator('.library-overview .empty').textContent()), 'unreachable: the overview does not say it waits for the server');
  check(await scr.locator('.library-overview .error').count() === 0, 'unreachable: the overview stacks an error box under the banner');
  down = false;
  await page.evaluate(() => document.dispatchEvent(new CustomEvent('api:reachable')));
  await scr.locator('ul.bars').first().waitFor();
  await page.close();
}

async function about(browser, vw) {
  const page = await browser.newPage({ viewport: { width: vw, height: 900 } });
  page.setDefaultTimeout(30000);
  page.on('pageerror', (e) => problems.push(`page error (about ${vw}): ${e.message}`));
  await page.goto(BASE + '/#about');
  const scr = page.locator('[data-screen="about"]');
  await scr.locator('.components table').waitFor();
  const t = await page.evaluate(() => {
    const wrap = document.querySelector('[data-screen="about"] .components');
    return { sw: wrap.scrollWidth, cw: wrap.clientWidth, cols: wrap.querySelectorAll('thead th').length };
  });
  check(t.cols === 3, `About at ${vw} px: the components table has ${t.cols} columns`);
  check(t.sw === t.cw, `About at ${vw} px: the components table scrolls inside its box (${t.sw} > ${t.cw})`);
  check(await scr.locator('dl.data-grid').count() === 1, `About at ${vw} px: no Data section`);
  await wide(page, `About at ${vw} px`);
  await page.close();
}

const LOG_ROWS = Array.from({ length: 20 }, (_, i) => ({ ts: 1767268800 + i * 60, event: i % 2 ? 'ask' : 'review',
  summary: i % 2 ? `"what limits the selectivity of kinase inhibitor number ${i} in cells?" (grounding 0.50)` : `Approved h:646b5ae0c1${10 + i} by R. Tester` }));
async function activity(browser, vw) {
  const page = await browser.newPage({ viewport: { width: vw, height: 900 } });
  page.setDefaultTimeout(30000);
  page.on('pageerror', (e) => problems.push(`page error (activity ${vw}): ${e.message}`));
  await page.route('**/log?n=20', (r) => r.fulfill(json(LOG_ROWS)));
  await page.goto(BASE + '/#about');
  const scr = page.locator('[data-screen="about"]');
  await scr.locator('.activity tbody tr').first().waitFor({ state: 'attached' });
  const at = `About activity at ${vw} px`;
  const shown = () => page.evaluate(() => [...document.querySelectorAll('[data-screen="about"] .activity tbody tr')].filter((tr) => tr.getClientRects().length).length);
  if (vw <= 760) {
    const g = await page.evaluate(() => {
      const tr = document.querySelector('[data-screen="about"] .activity tbody tr');
      const [when, ev, sum] = [...tr.children].map((td) => td.getBoundingClientRect());
      const row = tr.getBoundingClientRect();
      const th = document.querySelector('[data-screen="about"] .activity thead').getBoundingClientRect();
      return { sameLine: Math.abs(when.top - ev.top) < 2 && ev.left > when.right, below: sum.top >= ev.bottom - 1,
        full: sum.width >= row.width - 2, head: th.height };
    });
    check(g.sameLine, `${at}: time and event are not on one line`);
    check(g.below && g.full, `${at}: the summary is not under them at full width`);
    check(g.head <= 1, `${at}: the table header is visible`);
    check(await shown() === 8, `${at}: ${await shown()} rows show before 'Show more', expected 8`);
    const more = scr.locator('button.activity-more');
    check(await more.textContent() === 'Show 12 more', `${at}: the more button says ${await more.textContent()}`);
    check(await more.evaluate((b) => getComputedStyle(b).fontSize) === '13px', `${at}: the more button is not 13 px`);
    await more.click();
    check(await shown() === 20 && await more.getAttribute('aria-expanded') === 'true', `${at}: 'Show 12 more' did not show every row`);
  } else {
    check(await shown() === 20, `${at}: ${await shown()} rows show, expected 20`);
    check(!(await scr.locator('button.activity-more').isVisible()), `${at}: the phone-only more button shows`);
    check(await page.evaluate(() => document.querySelector('[data-screen="about"] .activity thead').getBoundingClientRect().height) > 20, `${at}: the table header is hidden`);
  }
  await wide(page, at);
  await page.close();
}

(async () => {
  if (!BASE) throw new Error('AISCI_UI_URL is not set');
  const browser = await chromium.launch();
  try {
    for (const vw of [390, 1280]) {
      await library(browser, vw);
      await browse(browser, vw);
      await about(browser, vw);
      await activity(browser, vw);
    }
    await unreachable(browser);
  } finally {
    await browser.close();
  }
  if (problems.length) { console.log(problems.join('\n')); process.exit(1); }
  console.log('ok: library and about at 390 and 1280 px');
})().catch((e) => {
  console.log([...problems, e && e.stack ? e.stack : String(e)].join('\n'));
  process.exit(2);
});
