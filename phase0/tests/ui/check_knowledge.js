/* The hypothesis ledger on the Knowledge screen in a real browser (run by tests/test_ui_playwright.py).

   GET /ledger and GET /reviews are answered from a 120-entry fixture (page.route), so the check
   does not depend on what other scripts left in the server's data directory.
   - '#knowledge/all': 50 rows, 'Show 50 more (70 remaining)' adds 50 and keeps focus on the button.
   - The text filter narrows the rows; clicking the p header sorts ascending (aria-sort, values in
     order), a second click descending.
   - '#knowledge/refuted' in a fresh page restores the refuted filter; choosing a chip rewrites the
     hash to '#knowledge/<status>'.
   - Details shows the pre-registered design hash; the parent link filters to that entry.
   - With promoted entries the default filter is 'promoted'; unreviewed promoted rows have
     Approve / Reject, reviewed ones the decision; '#knowledge/awaiting' lists the unreviewed ones.
   - Fit: at 1280x900 on 'promoted' and at 1600 on 'all' the table fits its box (scrollWidth <=
     clientWidth) with every Approve / Reject button inside it; at 768 and 390 the entries are
     blocks (no header row), nothing scrolls sideways and every p value and review button is
     on screen width-wise. Both in light and dark.
   - 'aspirin' in the text filter finds the entries whose claim names it.
   - The review form opens in a row under its entry, one at a time; Escape closes it and returns
     focus to the pressed button. A placeholder claim's form carries the warning; recording a
     review puts 'Approval recorded for <claim>.' in the page notice and focus on the row's Change.
   - The graph (GET /kg answered from a fixture too): five stat tiles, one row from 521 px and two
     columns at 390 with the odd last tile across the row (no orphan), no label on two lines; the
     tiles, cards and refuted table end at the same 960 px edge at 1600 while the ledger is wider;
     the refuted Domain cell ('chemistry') is one line at 768. In the blocks layout no number line
     item starts with a separator dot, and from a 600 px box the review buttons and Details share
     a row; the unpressed 'awaiting review' filter has no fill of its own.
   - A fresh data directory (empty /ledger and /kg): one empty state under the page header, both
     sections hidden, whichever response arrives first, and never the two per-section empty boxes
     on the way.
   Fails (exit 1) on any of these or on a console error or uncaught page error. Base URL:
   AISCI_UI_URL. Needs the `playwright` package on NODE_PATH. */
'use strict';

const { chromium } = require('playwright');

const BASE = process.env.AISCI_UI_URL;
const problems = [];
function check(cond, msg) { if (!cond) problems.push(msg); }

const STATUSES = ['promoted', 'supported', 'unsupported', 'refuted', 'designed'];
const id = (i) => 'h:' + i.toString(16).padStart(12, '0');
const ORACLE = { name: 'stub', kind: 'placeholder', label: 'placeholder oracle', assumed: false };
// A named chemistry claim with long SMILES on every tenth entry (all promoted): the widest claim cell.
const CLAIM = { arms: ['CC(C)Cc1ccc(C(C)C(=O)O)cc1CC(C)Cc1ccc(C(C)C(=O)O)cc1'], controls: ['CC(=O)Oc1ccccc1C(=O)O'], objective: 'quality',
  domain: 'chemistry', replicates: null, arm_labels: ['ibuprofen_dimer_with_a_long_name'], control_labels: ['aspirin'] };
const entries = Array.from({ length: 120 }, (_, i) => {
  const status = STATUSES[i % 5];
  return {
    id: id(i), statement: `cand${i} > base${i} on quality in chemistry`, status,
    p: status === 'designed' ? null : Number((0.9 - i * 0.007).toFixed(4)), holdout_p: null,
    effect: (i % 7) * 0.1 - 0.3, round: i % 4, op: i ? 'evolve' : 'domain', domain: i % 3 ? 'chemistry' : 'optimization',
    claim: i % 10 === 0 ? CLAIM : null,
    oracle: status === 'designed' ? null : ORACLE, n: status === 'designed' ? 0 : 6,
    design_hash: `design${i}`, parent: i ? id(i - 1) : null, notes: [], supporting: ['2401.00001'],
    created: 1767268800 + i, bh_significant: null,
  };
});
const counts = Object.fromEntries(STATUSES.map((s) => [s, entries.filter((e) => e.status === s).length]));
counts.total = entries.length;
const LEDGER = { counts, entries, lessons_items: {}, fdr: {} };
const REVIEWS = { latest: { [id(5)]: { entry_id: id(5), decision: 'approved', note: 'checked', reviewer: 'Ada', ts: 1767268800 },
  [id(10)]: { entry_id: id(10), decision: 'rejected', note: '', ts: 1767268800,
    reviewer: 'A Reviewer With A Fairly Long Name That Goes On And On For Eighty Characters Total' } },
  awaiting_review: counts.promoted - 2 };

const json = (body) => ({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
const ledgerRows = '[data-screen="knowledge"] tr[data-id]';

const KG = {
  stats: { nodes: 16, edges: 23, claims: 7, candidates: 4, domains: 2, refuted: 2, campaign_findings: 0, scored_objectives: 2 },
  findings: [
    { domain: 'chemistry', objective: 'quality', best: [['CCO', 0.83], ['CCN', 0.82]], oracle: { ...ORACLE, assumed: true } },
    { domain: 'biology', objective: 'hydrophobicity', best: [['KLAKLAKKLA', 0.52]],
      oracle: { name: 'peptide', kind: 'heuristic', label: 'sequence heuristic', assumed: true } }],
  refuted: [
    { domain: 'chemistry', subject: 'Cc1ccccc1 > Cn1cnc2c1c(=O)n(C)c(=O)n2C on quality in chemistry', objective: 'quality',
      reason: 'failed held-out replication' },
    { domain: 'biology', subject: 'KLAKLAKKLA > MEMEMEMEME on hydrophobicity in biology', objective: 'hydrophobicity',
      reason: 'failed held-out replication' }],
};
const EMPTY_KG = { stats: { nodes: 0, edges: 0, claims: 0, candidates: 0, domains: 0, refuted: 0, campaign_findings: 0,
  scored_objectives: 0 }, findings: [], refuted: [] };

async function fresh(browser, hash, { width = 1280, height = 720, scheme = 'light', kg = KG, ledger = LEDGER, delays = {}, wait = true } = {}) {
  const page = await browser.newPage({ viewport: { width, height } });
  await page.emulateMedia({ colorScheme: scheme });
  page.setDefaultTimeout(30000);
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console error (${hash}): ${m.text()}`); });
  page.on('pageerror', (e) => problems.push(`page error (${hash}): ${e.message}`));
  const later = (ms) => new Promise((ok) => setTimeout(ok, ms || 0));
  await page.route(/\/ledger$/, async (r) => { await later(delays.ledger); await r.fulfill(json(ledger)); });
  await page.route(/\/kg$/, async (r) => { await later(delays.kg); await r.fulfill(json(kg)); });
  await page.route(/\/reviews$/, (r) => r.fulfill(json(REVIEWS)));
  await page.route(/\/ledger\/[^/]+\/review$/, (r) => {
    const entryId = decodeURIComponent(r.request().url().split('/ledger/')[1].split('/')[0]);
    const body = JSON.parse(r.request().postData() || '{}');
    return r.fulfill({ status: 201, contentType: 'application/json',
      body: JSON.stringify({ entry_id: entryId, decision: body.decision, note: body.note || '', reviewer: body.reviewer || '', ts: 1767268800 }) });
  });
  if (!wait) await page.addInitScript(() => {
    // Record whether both sections ever showed an empty box at the same time (the old double state).
    window.__double = false;
    new MutationObserver(() => {
      const secs = [...document.querySelectorAll('[data-screen="knowledge"] section.section')];
      if (secs.length === 2 && secs.every((s) => !s.hidden && s.querySelector('.empty'))) window.__double = true;
    }).observe(document, { childList: true, subtree: true, attributes: true });
  });
  await page.goto(BASE + '/' + hash);
  if (wait) await page.locator(ledgerRows).first().waitFor();
  return page;
}
const rowIds = (page) => page.$$eval('[data-screen="knowledge"] tr[data-id]', (rs) => rs.map((r) => r.dataset.id));
const pressed = (page) => page.$$eval('[data-screen="knowledge"] .chips button[aria-pressed="true"]', (bs) => bs.map((b) => b.dataset.status));

async function main() {
  if (!BASE) throw new Error('AISCI_UI_URL is not set');
  const browser = await chromium.launch();
  try {
    // 1. Paging on 'all'.
    let page = await fresh(browser, '#knowledge/all');
    const scr = page.locator('[data-screen="knowledge"]');
    check((await pressed(page)).join() === 'all', `#knowledge/all: pressed ${await pressed(page)}`);
    check((await rowIds(page)).length === 50, `first page: ${(await rowIds(page)).length} rows`);
    const more = scr.locator('button[data-more]');
    check((await more.textContent()) === 'Show 50 more (70 remaining)', `more button: ${await more.textContent()}`);
    await more.click();
    check((await rowIds(page)).length === 100, `after Show more: ${(await rowIds(page)).length} rows`);
    check(await page.evaluate(() => document.activeElement && document.activeElement.hasAttribute('data-more')),
      'focus left the Show more button');

    // 2. Sort by p: ascending (nulls last), then descending.
    await scr.locator('button[data-sort="p"]').click();
    // a missing value is an empty cell with the visually hidden text 'not tested'
    let ps = await page.$$eval(ledgerRows, (rs) => rs.map((r) => r.children[3].textContent));
    const nums = ps.filter((p) => p !== 'not tested').map(Number);
    check(nums.every((v, i) => i === 0 || nums[i - 1] <= v), `ascending p: ${nums.slice(0, 8)}`);
    check(ps.indexOf('not tested') < 0 || ps.slice(ps.indexOf('not tested')).every((p) => p === 'not tested'), 'untested rows are not last');
    check(!ps.includes('—'), 'a missing p is printed as a dash');
    check((await scr.locator('th[aria-sort]').getAttribute('aria-sort')) === 'ascending', 'aria-sort is not ascending');
    check(await page.evaluate(() => document.activeElement && document.activeElement.dataset.sort === 'p'), 'focus left the p header');
    await scr.locator('button[data-sort="p"]').click();
    check((await scr.locator('th[aria-sort]').getAttribute('aria-sort')) === 'descending', 'aria-sort is not descending');
    ps = await page.$$eval(ledgerRows, (rs) => rs.map((r) => Number(r.children[3].textContent)).filter((v) => !isNaN(v)));
    check(ps.every((v, i) => i === 0 || ps[i - 1] >= v), `descending p: ${ps.slice(0, 8)}`);

    // 3. Text filter.
    await scr.locator('input[name="ledger-text"]').fill('cand11 >');
    const narrowed = await rowIds(page);
    check(narrowed.length === 1 && narrowed[0] === id(11), `text filter: ${narrowed}`);
    await scr.locator('input[name="ledger-text"]').fill('');

    // 4. Chips rewrite the hash.
    await scr.locator('.chips button[data-status="supported"]').click();
    check((await page.evaluate(() => location.hash)) === '#knowledge/supported', `hash after chip: ${await page.evaluate(() => location.hash)}`);
    await page.close();

    // 5. '#knowledge/refuted' restores the filter; Details shows the design hash; the parent link filters.
    page = await fresh(browser, '#knowledge/refuted');
    check((await pressed(page)).join() === 'refuted', `#knowledge/refuted: pressed ${await pressed(page)}`);
    const refutedIds = await rowIds(page);
    check(refutedIds.length === counts.refuted && refutedIds.every((x) => parseInt(x.slice(2), 16) % 5 === 3), `refuted rows: ${refutedIds.length}`);
    await page.locator(`button[data-details="${id(8)}"]`).click();
    const detail = page.locator('[data-screen="knowledge"] tr.detail');
    const detailText = await detail.textContent();
    check(detailText.includes('design8'), `details: ${detailText}`);
    check((await detail.locator('a[target="_blank"]').getAttribute('href')) === 'https://arxiv.org/abs/2401.00001', 'supporting link');
    await detail.locator(`a[data-parent="${id(7)}"]`).click();
    check((await rowIds(page)).join() === id(7), `parent link: rows ${await rowIds(page)}`);
    check((await page.evaluate(() => location.hash)) === `#knowledge/entry/${encodeURIComponent(id(7))}`, `hash after parent link: ${await page.evaluate(() => location.hash)}`);
    await page.close();

    // 6. Default filter and reviews.
    page = await fresh(browser, '#knowledge');
    check((await pressed(page)).join() === 'promoted', `default filter: ${await pressed(page)}`);
    await page.locator('.chips button[data-status="awaiting"]').waitFor();
    const reviewed = page.locator(`tr[data-id="${id(5)}"]`);
    check((await reviewed.locator('.review .st-approved').textContent()) === 'approved', 'reviewed row shows no decision');
    check((await reviewed.locator('.review-by').textContent()).startsWith('Ada · '), 'reviewed row shows no reviewer line');
    check((await page.locator(`tr[data-id="${id(0)}"] button[data-decision]`).count()) === 2, 'unreviewed row has no Approve / Reject');
    await page.close();
    page = await fresh(browser, '#knowledge/awaiting');
    await page.locator('.chips button[data-status="awaiting"][aria-pressed="true"]').waitFor();
    const awaiting = await rowIds(page);
    check(awaiting.length === counts.promoted - 2 && !awaiting.includes(id(5)), `awaiting rows: ${awaiting.length}`);
    await page.close();

    // 7. The review form: under its entry, one at a time, Escape closes it and returns focus.
    page = await fresh(browser, '#knowledge/promoted');
    await page.locator(`tr[data-id="${id(0)}"] button[data-decision="approved"]`).click();
    check(await page.evaluate((x) => { const tr = document.querySelector(`tr[data-id="${x}"]`);
      return Boolean(tr.nextElementSibling && tr.nextElementSibling.matches('tr.review-row') && tr.nextElementSibling.querySelector('form')); }, id(0)),
    'the review form is not in a row under its entry');
    check(await page.evaluate(() => document.activeElement && document.activeElement.name === 'note'), 'focus is not in the note');
    await page.locator(`tr[data-id="${id(15)}"] button[data-decision="rejected"]`).click();
    check((await page.locator('[data-screen="knowledge"] form.review-form').count()) === 1, 'two review forms are open');
    check((await page.locator(`tr[data-id="${id(0)}"] button[data-decision="approved"]`).getAttribute('aria-expanded')) === 'false',
      'the first form\'s button still reads expanded');
    await page.keyboard.press('Escape');
    check((await page.locator('[data-screen="knowledge"] form.review-form').count()) === 0, 'Escape did not close the review form');
    check(await page.evaluate((x) => { const a = document.activeElement; return Boolean(a && a.dataset.decision === 'rejected' && a.closest(`tr[data-id="${x}"]`)); }, id(15)),
      'Escape did not return focus to the Reject button');
    // 7b. A placeholder claim's form warns; recording a review is confirmed and focus goes to Change.
    await page.locator(`tr[data-id="${id(0)}"] button[data-decision="approved"]`).click();
    const warnText = await page.locator('[data-screen="knowledge"] form.review-form .warning.warn').textContent();
    check(warnText.startsWith('Scored by the placeholder oracle (random scores).'), `placeholder warning: ${warnText}`);
    await page.locator('[data-screen="knowledge"] form.review-form button[type="submit"]').click();
    await page.locator(`tr[data-id="${id(0)}"] button.change-review`).waitFor();
    const noticeText = await page.locator('#notice').textContent();
    check(/^Approval recorded for .+\./.test(noticeText.trim()), `notice after approving: ${noticeText}`);
    check(await page.evaluate((x) => { const a = document.activeElement; return Boolean(a && a.matches('button.change-review') && a.closest(`tr[data-id="${x}"]`)); }, id(0)),
      'focus is not on the Change button after a review');
    check((await page.locator(`tr[data-id="${id(0)}"] .review-by`).textContent()).startsWith('no name given · '), 'review line without a name');
    await page.locator(`tr[data-id="${id(15)}"] button[data-decision="rejected"]`).click();
    await page.locator('[data-screen="knowledge"] form.review-form button[type="submit"]').click();
    await page.locator(`tr[data-id="${id(15)}"] button.change-review`).waitFor();
    check(/^Rejection recorded for .+\./.test((await page.locator('#notice').textContent()).trim()), 'notice after rejecting');
    // 8. 'aspirin' finds the entries whose claim names it.
    await page.locator('input[name="ledger-text"]').fill('aspirin');
    const named = await rowIds(page);
    const want = entries.filter((e) => e.claim && e.status === 'promoted').map((e) => e.id);
    check(named.join() === want.join(), `aspirin filter: ${named} (want ${want})`);
    await page.close();

    // 9. Fit: the table and its review buttons at 1280 and 1600; blocks at 768 and 390.
    for (const scheme of ['light', 'dark']) {
      for (const [width, hash, table] of [[1280, '#knowledge/promoted', true], [1600, '#knowledge/all', true],
        [768, '#knowledge/all', false], [390, '#knowledge/all', false]]) {
        page = await fresh(browser, hash, { width, height: 900, scheme });
        await page.locator('[data-screen="knowledge"] button[data-decision]').first().waitFor();
        const m = await page.evaluate(() => {
          const wrap = document.querySelector('[data-screen="knowledge"] .ledger .table-wrap');
          const w = wrap.getBoundingClientRect();
          const out = (r) => r.width === 0 || r.left < Math.max(0, w.left) - 1 || r.right > Math.min(w.right, innerWidth) + 1;
          const buttons = [...wrap.querySelectorAll('button[data-decision]')].map((b) => b.getBoundingClientRect());
          const ps = [...wrap.querySelectorAll('tr[data-id] td.c-p:not(.is-empty)')].map((td) => td.getBoundingClientRect());
          return { sw: wrap.scrollWidth, cw: wrap.clientWidth, page: document.documentElement.scrollWidth, vw: document.documentElement.clientWidth,
            head: getComputedStyle(wrap.querySelector('thead')).display, buttons: buttons.length, hidden: buttons.filter(out).length,
            ps: ps.length, psHidden: ps.filter(out).length };
        });
        const where = `${width} px ${scheme} ${hash}`;
        check(m.sw <= m.cw, `${where}: the ledger scrolls sideways (${m.sw} > ${m.cw})`);
        check(m.page <= m.vw, `${where}: the page is ${m.page} px wide`);
        check(m.buttons > 0 && m.hidden === 0, `${where}: ${m.hidden} of ${m.buttons} review buttons are outside the table box`);
        check(m.ps > 0 && m.psHidden === 0, `${where}: ${m.psHidden} of ${m.ps} p values are outside the table box`);
        check(table ? m.head !== 'none' : m.head === 'none', `${where}: header row display ${m.head}`);
        await page.close();
      }
    }

    // 10. The graph: tiles, the shared right edge, the refuted Domain cell; the ledger blocks.
    for (const scheme of ['light', 'dark']) {
      for (const width of [390, 521, 768, 1280, 1600]) {
        page = await fresh(browser, '#knowledge/all', { width, height: 900, scheme });
        await page.locator('[data-screen="knowledge"] .kg-stats').waitFor();
        await page.locator('[data-screen="knowledge"] button[data-decision]').first().waitFor();
        const g = await page.evaluate(() => {
          const scr = document.querySelector('[data-screen="knowledge"]');
          const box = (n) => n.getBoundingClientRect();
          const tiles = [...scr.querySelectorAll('.kg-stats .stat')].map((t) => {
            const r = box(t); const l = t.querySelector('.l');
            return { top: Math.round(r.top), left: Math.round(r.left), w: Math.round(r.width), lh: l.getBoundingClientRect().height,
              line: parseFloat(getComputedStyle(l).lineHeight) || 20, over: l.scrollWidth > t.clientWidth };
          });
          const strip = box(scr.querySelector('.kg-stats'));
          const right = ['.kg-stats', '.kg-cards', '.kg-refuted'].map((s) => Math.round(box(scr.querySelector(s)).right));
          const ledgerRight = Math.round(box(scr.querySelector('.ledger')).right);
          const dom = scr.querySelector('.kg-refuted td.kg-c-domain');
          const range = document.createRange(); range.selectNodeContents(dom);
          const domLines = new Set([...range.getClientRects()].map((r) => Math.round(r.top))).size;
          const dots = [...scr.querySelectorAll('.ledger tr[data-id] td.l2')].filter((td) => /\u00b7/.test(getComputedStyle(td, '::before').content)).length;
          const chips = [...scr.querySelectorAll('.ledger td.c-domain .chip')].filter((c) => c.getBoundingClientRect().height > 30).length;
          const aw = scr.querySelector('.chips button[data-status="awaiting"]');
          const all = scr.querySelector('.chips button[data-status="designed"]');
          const pending = scr.querySelector('.ledger tr[data-id] td.c-review .review-buttons');
          const det = pending && pending.closest('tr').querySelector('td.c-details button');
          const sameRow = pending && det ? Math.abs(box(det).top - box(pending).top) < box(pending).height : null;
          return { tiles, stripW: Math.round(strip.width), stripLeft: Math.round(strip.left), right, ledgerRight, domLines, dots, chips,
            awBg: getComputedStyle(aw).backgroundColor, allBg: getComputedStyle(all).backgroundColor,
            awBorder: getComputedStyle(aw).borderTopColor, allBorder: getComputedStyle(all).borderTopColor,
            ledgerW: Math.round(box(scr.querySelector('.ledger')).width), sameRow,
            page: document.documentElement.scrollWidth, vw: document.documentElement.clientWidth };
        });
        const where = `graph ${width} px ${scheme}`;
        check(g.tiles.length === 5, `${where}: ${g.tiles.length} tiles`);
        check(g.tiles.every((t) => t.lh < t.line * 1.5 && !t.over), `${where}: a tile label wraps or overflows ${JSON.stringify(g.tiles)}`);
        const rows = new Set(g.tiles.map((t) => t.top)).size;
        if (width <= 520) {
          check(rows === 3 && g.tiles[4].w === g.stripW && g.tiles[0].w === g.tiles[1].w && g.tiles[0].top === g.tiles[1].top,
            `${where}: tiles are not two columns with the last across ${JSON.stringify(g.tiles)}`);
        } else {
          check(rows === 1, `${where}: tiles take ${rows} rows`);
        }
        if (width >= 1280) {
          check(new Set(g.right).size === 1 && g.right[0] - g.stripLeft <= 961, `${where}: graph parts end at ${g.right} (left ${g.stripLeft})`);
          if (width === 1600) check(g.ledgerRight > g.right[0] + 100, `${where}: the ledger is not wider than the graph (${g.ledgerRight})`);
        }
        if (width >= 768) check(g.domLines === 1, `${where}: the refuted Domain cell takes ${g.domLines} lines`);
        check(g.dots === 0, `${where}: ${g.dots} number items start with a separator dot`);
        check(g.chips === 0, `${where}: ${g.chips} oracle labels in the Domain column take two lines`);
        check(g.awBg === g.allBg && g.awBorder === g.allBorder, `${where}: the awaiting filter has its own fill (${g.awBg} / ${g.awBorder})`);
        if (g.ledgerW >= 600 && g.ledgerW < 960) check(g.sameRow === true, `${where}: review buttons and Details are not on one row`);
        check(g.page <= g.vw, `${where}: the page is ${g.page} px wide`);
        await page.close();
      }
    }

    // 11. A fresh data directory: one empty state, whichever response arrives first.
    for (const delays of [{ kg: 400 }, { ledger: 400 }, {}]) {
      page = await fresh(browser, '#knowledge', { kg: EMPTY_KG, ledger: { counts: { total: 0 }, entries: [] }, delays, wait: false });
      await page.locator('[data-screen="knowledge"] .kg-nothing .empty').waitFor();
      await page.waitForTimeout(500);
      const e = await page.evaluate(() => {
        const scr = document.querySelector('[data-screen="knowledge"]');
        return { empties: [...scr.querySelectorAll('.empty')].filter((x) => x.getClientRects().length).length,
          sections: [...scr.querySelectorAll('section.section')].filter((x) => !x.hidden).length,
          stats: scr.querySelectorAll('.kg-stats').length, text: scr.querySelector('.kg-nothing').textContent,
          href: scr.querySelector('.kg-nothing a').getAttribute('href'), double: window.__double };
      });
      const where = `fresh data dir ${JSON.stringify(delays)}`;
      check(e.empties === 1 && e.sections === 0 && e.stats === 0, `${where}: ${e.empties} empty boxes, ${e.sections} sections, ${e.stats} stat strips`);
      check(e.text.startsWith('Nothing has been tested yet.') && e.href === '#research', `${where}: ${e.text}`);
      check(!e.double, `${where}: both per-section empty boxes showed on the way`);
      await page.close();
    }
  } finally {
    await browser.close();
  }
  if (problems.length) {
    console.error(problems.join('\n'));
    process.exit(1);
  }
  console.log('knowledge ledger: ok');
}

main().catch((e) => { console.error(e); process.exit(1); });
