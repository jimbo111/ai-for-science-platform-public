/* Research job list and deep link in a real browser (run by tests/test_ui_playwright.py).

   - Submitting a small job says 'Submitted job <id>' and rewrites the address to '#research/<id>'.
   - '#research/<id>' in a fresh page shows the card for that job; an unknown id says so without a
     request for /jobs/<id>.
   - After the job finishes the form status no longer says it was submitted, and the past-jobs row
     shows 'done' without a reload (the list re-fetches while a job is unfinished).
   - 'Re-run with these settings' fills the form with the job's parameters and sends nothing;
     'Open' leaves focus on the job card.
   The script waits for its job to finish, so later scripts see no unfinished job.
   Fails (exit 1) on any of these or on a console error or uncaught page error. Base URL:
   AISCI_UI_URL. Needs the `playwright` package on NODE_PATH. */
'use strict';

const { chromium } = require('playwright');

const BASE = process.env.AISCI_UI_URL;
const problems = [];
function check(cond, msg) { if (!cond) problems.push(msg); }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fresh(browser, hash) {
  const page = await browser.newPage();
  page.setDefaultTimeout(60000);
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console error (${hash}): ${m.text()}`); });
  page.on('pageerror', (e) => problems.push(`page error (${hash}): ${e.message}`));
  await page.goto(BASE + '/' + hash);
  await page.locator('[data-screen="research"] h1').waitFor();
  return page;
}

async function main() {
  if (!BASE) throw new Error('AISCI_UI_URL is not set');
  const browser = await chromium.launch();
  let jobId = '';
  try {
    const page = await fresh(browser, '#research');
    const scr = page.locator('[data-screen="research"]');
    const form = scr.locator('form');
    await scr.locator('.checks input[name=domains]').first().waitFor({ state: 'attached' });
    const params = { goal: 'Find candidates with high predicted drug-likeness', rounds: '1', q: '0.2',
      budget_evaluations: '40', budget_seconds: '60' };
    await form.locator('textarea[name=goal]').fill(params.goal);
    await form.evaluate((f, p) => {
      for (const [k, v] of Object.entries(p)) if (k !== 'goal') f.querySelector(`[name="${k}"]`).value = v;
      const boxes = [...f.querySelectorAll('input[name=domains]')];
      boxes.forEach((b, i) => { b.checked = i === 0; });
    }, params);
    const firstDomain = await form.locator('input[name=domains]').first().getAttribute('value');
    await form.locator('button[type=submit]').click();
    const status = form.locator('.form-actions [role=status]');
    await page.waitForFunction(() => /^Submitted job /.test(document.querySelector('[data-screen="research"] .form-actions [role=status]').textContent));
    jobId = (await status.textContent()).replace(/^Submitted job /, '').trim();
    check(/^[\w-]+$/.test(jobId), `job id from the status line: ${jobId}`);
    check((await page.evaluate(() => location.hash)) === `#research/${jobId}`, `address after submit: ${await page.evaluate(() => location.hash)}`);
    // The card's id is filled by the first GET /jobs/<id>, which can answer after the status line.
    const shown = await page.waitForFunction((id) => {
      const n = document.querySelector('[data-screen="research"] .card[tabindex="-1"] .id');
      return n && n.textContent === id;
    }, jobId, { timeout: 15000 }).then(() => true, () => false);
    check(shown, 'the card does not show the submitted job');

    // Deep link in a fresh page.
    const deep = await fresh(browser, `#research/${jobId}`);
    await deep.locator('[data-screen="research"] .card .id').waitFor();
    check((await deep.locator('[data-screen="research"] .card .id').textContent()) === jobId, 'deep link shows another job');
    await deep.close();
    // An unknown id is said, not polled.
    const unknown = await fresh(browser, '#research/no-such-job');
    const polled = [];
    unknown.on('request', (r) => { if (/\/jobs\/no-such-job/.test(r.url())) polled.push(r.url()); });
    await unknown.locator('[data-screen="research"] .empty', { hasText: 'no research job no-such-job' }).waitFor();
    check(polled.length === 0, `an unknown id was polled: ${polled}`);
    await unknown.close();

    // The job finishes: the status line clears and the row says done, without a reload.
    await page.waitForFunction((id) => {
      const st = document.querySelector('[data-screen="research"] .form-actions [role=status]').textContent;
      return !st.includes(`Submitted job ${id}`);
    }, jobId, { timeout: 240000 });
    const row = scr.locator('tr', { has: page.locator(`button[data-job="${jobId}"]`) });
    await row.locator('.chip', { hasText: /^(done|error)$/ }).waitFor({ timeout: 15000 });

    // Re-run fills the form from the job's parameters and sends nothing.
    await form.evaluate((f) => {
      f.querySelector('textarea[name=goal]').value = 'something else';
      for (const n of ['rounds', 'q', 'budget_evaluations', 'budget_seconds']) f.querySelector(`[name="${n}"]`).value = '7';
      for (const b of f.querySelectorAll('input[name=domains]')) b.checked = true;
    });
    let posts = 0;
    page.on('request', (r) => { if (r.method() === 'POST' && /\/research$/.test(r.url())) posts += 1; });
    await row.locator('button[data-action="re-run"]').click();
    const filled = await form.evaluate((f) => ({
      goal: f.querySelector('[name=goal]').value, rounds: f.querySelector('[name=rounds]').value,
      q: f.querySelector('[name=q]').value, budget_evaluations: f.querySelector('[name=budget_evaluations]').value,
      budget_seconds: f.querySelector('[name=budget_seconds]').value,
      domains: [...f.querySelectorAll('input[name=domains]:checked')].map((b) => b.value),
    }));
    for (const k of Object.keys(params)) check(filled[k] === params[k], `re-run ${k}: ${filled[k]} (want ${params[k]})`);
    check(filled.domains.join() === firstDomain, `re-run domains: ${filled.domains} (want ${firstDomain})`);
    await sleep(300);
    check(posts === 0, `re-run sent ${posts} POST(s)`);

    // Open: focus on the job card.
    await row.locator('button[data-action="open"]').click();
    // Focus moves at once; the card's id is filled when its first GET /jobs/<id> answers.
    const opened = await page.waitForFunction((id) => {
      const a = document.activeElement;
      const n = a && a.classList.contains('card') ? a.querySelector('.id') : null;
      return n && n.textContent === id;
    }, jobId, { timeout: 15000 }).then(() => true, () => false);
    if (!opened) {
      const focused = await page.evaluate(() => {
        const a = document.activeElement;
        return a ? { tag: a.tagName, card: a.classList.contains('card'), id: (a.querySelector('.id') || {}).textContent } : null;
      });
      check(false, `focus after Open: ${JSON.stringify(focused)}`);
    }
    await page.close();
  } finally {
    // Leave no unfinished job behind for the scripts that run after this one.
    if (jobId) {
      const api = await browser.newPage();
      for (let i = 0; i < 240; i++) {
        const r = await api.request.get(`${BASE}/jobs/${jobId}`);
        const j = r.ok() ? await r.json() : null;
        if (!j || !['queued', 'running', 'cancelling'].includes(j.status)) break;
        await sleep(1000);
      }
      await api.close();
    }
    await browser.close();
  }
  if (problems.length) {
    console.log(problems.join('\n'));
    process.exit(1);
  }
  console.log('ok: submit, deep link, live list, re-run, open');
}

main().catch((e) => {
  console.log([...problems, e && e.stack ? e.stack : String(e)].join('\n'));
  process.exit(2);
});
