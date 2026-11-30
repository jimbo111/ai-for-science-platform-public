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
const entries = Array.from({ length: 120 }, (_, i) => {
  const status = STATUSES[i % 5];
  return {
    id: id(i), statement: `cand${i} > base${i} on quality in chemistry`, status,
    p: status === 'designed' ? null : Number((0.9 - i * 0.007).toFixed(4)), holdout_p: null,
    effect: (i % 7) * 0.1 - 0.3, round: i % 4, op: i ? 'evolve' : 'domain', domain: 'chemistry', claim: null,
    oracle: status === 'designed' ? null : ORACLE, n: status === 'designed' ? 0 : 6,
    design_hash: `design${i}`, parent: i ? id(i - 1) : null, notes: [], supporting: ['2401.00001'],
    created: 1767268800 + i, bh_significant: null,
  };
});
const counts = Object.fromEntries(STATUSES.map((s) => [s, entries.filter((e) => e.status === s).length]));
counts.total = entries.length;
const LEDGER = { counts, entries, lessons_items: {}, fdr: {} };
const REVIEWS = { latest: { [id(5)]: { entry_id: id(5), decision: 'approved', note: 'checked', reviewer: 'Ada', ts: 1767268800 } },
  awaiting_review: counts.promoted - 1 };

const json = (body) => ({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
const ledgerRows = '[data-screen="knowledge"] tr[data-id]';

async function fresh(browser, hash) {
  const page = await browser.newPage();
  page.setDefaultTimeout(30000);
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console error (${hash}): ${m.text()}`); });
  page.on('pageerror', (e) => problems.push(`page error (${hash}): ${e.message}`));
  await page.route(/\/ledger$/, (r) => r.fulfill(json(LEDGER)));
  await page.route(/\/reviews$/, (r) => r.fulfill(json(REVIEWS)));
  await page.goto(BASE + '/' + hash);
  await page.locator(ledgerRows).first().waitFor();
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
    let ps = await page.$$eval(ledgerRows, (rs) => rs.map((r) => r.children[3].textContent));
    const nums = ps.filter((p) => p !== '—').map(Number);
    check(nums.every((v, i) => i === 0 || nums[i - 1] <= v), `ascending p: ${nums.slice(0, 8)}`);
    check(ps.indexOf('—') < 0 || ps.slice(ps.indexOf('—')).every((p) => p === '—'), 'untested rows are not last');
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
    check((await reviewed.textContent()).includes('approved by Ada'), 'reviewed row shows no decision');
    check((await page.locator(`tr[data-id="${id(0)}"] button[data-decision]`).count()) === 2, 'unreviewed row has no Approve / Reject');
    await page.close();
    page = await fresh(browser, '#knowledge/awaiting');
    await page.locator('.chips button[data-status="awaiting"][aria-pressed="true"]').waitFor();
    const awaiting = await rowIds(page);
    check(awaiting.length === counts.promoted - 1 && !awaiting.includes(id(5)), `awaiting rows: ${awaiting.length}`);
    await page.close();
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
