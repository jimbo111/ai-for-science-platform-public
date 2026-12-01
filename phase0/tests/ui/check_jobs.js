/* Research job list and deep link in a real browser (run by tests/test_ui_playwright.py).

   - Submitting a small job says 'Submitted job <id>', rewrites the address to '#research/<id>',
     scrolls the job card to the top of the viewport and focuses it.
   - '#research/<id>' in a fresh page shows the card for that job; an unknown id says so without a
     request for /jobs/<id>.
   - After the job finishes the form status no longer says it was submitted, and the past-jobs row
     shows 'done' without a reload (the list re-fetches while a job is unfinished); the list is
     ul.jobs, and the row of the job on the card is aria-current.
   - 'Re-run with these settings' fills the form with the job's parameters and sends nothing;
     'Open' leaves focus on the job card, scrolled to the top of the viewport.
   - Staged with page.route (a real small job finishes in under a second): queued, running before
     its first progress report, running with one, stopping and not updating. In every live state
     the space under the card's last visible child equals the card's top padding (empty live
     regions take no space). Queued: the bar at 0 and the 'one at a time' line. Starting: the
     headline 'Starting…' and an indeterminate bar. Running: the figures lead with what the bar
     measures ('1 of 3 rounds done · 412 of 2,000 evaluations', also its aria-valuetext) and the
     time reads '… of 10:00 time budget'. Stop: 'Stopping…', aria-disabled, still focusable, and a
     second click sends nothing. Not updating: a warning notice with the bold lead 'Not updating'
     and a time figure that stands still until the job can be read again.
   - A finished run with promoted claims at 768 px: the promoted table is stacked by its own width
     (no sideways scroll inside it), with 'Review in ledger' in the header and 'Review these N
     claims' under the table going to the same place.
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
  // The card's top sits at its scroll margin, or the page is scrolled as far as it goes (a short
  // page cannot bring the card higher).
  await page.addInitScript(() => {
    window.atTopOf = (c) => Math.abs(c.getBoundingClientRect().top - parseFloat(getComputedStyle(c).scrollMarginTop)) < 4
      || (c.getBoundingClientRect().top > 0 && window.scrollY >= document.documentElement.scrollHeight - window.innerHeight - 1);
  });
  await page.goto(BASE + '/' + hash);
  await page.locator('[data-screen="research"] h1').waitFor();
  return page;
}

/* A page whose /jobs and /jobs/st1 answers come from `state()`; returns { page, hits }. Failed
   loads of the staged outage are expected in the console. */
async function stagedPage(browser, viewport, state) {
  const page = await browser.newPage({ viewport });
  page.setDefaultTimeout(30000);
  page.on('pageerror', (e) => problems.push(`page error (staged): ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) problems.push(`console error (staged): ${m.text()}`); });
  const hits = { cancel: 0 };
  await page.route(/\/jobs(\/[^?]*)?(\?.*)?$/, async (route) => {
    const path = new URL(route.request().url()).pathname;
    const st = state();
    if (path === '/jobs') return route.fulfill({ json: [{ ...st.job, result: undefined }] });
    if (path === '/jobs/st1/cancel') { hits.cancel += 1; return route.fulfill({ status: 202, json: st.cancel() }); }
    if (path === '/jobs/st1') {
      if (st.offline) return route.abort('connectionrefused');
      return route.fulfill({ json: st.job });
    }
    return route.continue();
  });
  return { page, hits };
}

/* The card's spacing and live figures (see the header). */
async function cardFacts(page) {
  return page.evaluate(() => {
    const c = document.querySelector('[data-screen="research"] .job-card');
    const cs = getComputedStyle(c);
    const kids = [...c.children].filter((k) => k.getBoundingClientRect().height > 1);
    const last = kids[kids.length - 1];
    const bar = c.querySelector('.job-progress progress');
    const figs = c.querySelector('.job-figures');
    return {
      below: c.getBoundingClientRect().bottom - parseFloat(cs.borderBottomWidth) - last.getBoundingClientRect().bottom,
      pad: parseFloat(cs.paddingTop),
      headline: c.querySelector('.job-headline').textContent,
      value: bar ? bar.getAttribute('value') : null,
      indeterminate: bar ? bar.matches(':indeterminate') : null,
      valuetext: bar ? bar.getAttribute('aria-valuetext') : null,
      figure: figs ? figs.children[0].textContent : '',
      clock: figs ? figs.children[1].textContent : '',
      help: (c.querySelector('.job-live-help:not([hidden])') || {}).textContent || '',
    };
  });
}

async function stagedStates(browser) {
  const t = () => Date.now() / 1000;
  const params = { goal: 'Staged goal', rounds: 3, q: 0.1, domains: null, budget_evaluations: 2000, budget_seconds: 600 };
  const known = { phase: 'round done', round: 1, rounds: 3, evaluations: 412, budget_evaluations: 2000, seconds: 30,
    budget_seconds: 600, tested: 8, promoted: 1 };
  let job = { id: 'st1', kind: 'research', status: 'queued', created: t() - 20, params, progress: null };
  let offline = false;
  const cancel = () => { job = { ...job, status: 'cancelling' }; return { job_id: 'st1', status: 'cancelling' }; };
  const { page, hits } = await stagedPage(browser, { width: 1280, height: 900 }, () => ({ job, offline, cancel }));
  const spaced = (f, what) => check(Math.abs(f.below - f.pad) <= 1, `${what}: ${f.below}px under the last child, top padding ${f.pad}px`);
  await page.goto(BASE + '/#research/st1');
  const card = page.locator('[data-screen="research"] .job-card');
  await card.locator('.job-headline', { hasText: /^Queued/ }).waitFor();
  let f = await cardFacts(page);
  spaced(f, 'queued');
  check(f.value === '0' && f.help === 'Runs one at a time; this page keeps checking.', `queued: ${JSON.stringify(f)}`);

  job = { ...job, status: 'running', started: t() - 5 };
  await card.locator('.job-headline', { hasText: 'Starting…' }).waitFor();
  f = await cardFacts(page);
  spaced(f, 'starting');
  check(f.indeterminate === true && /of 10:00 time budget$/.test(f.clock), `starting: ${JSON.stringify(f)}`);

  job = { ...job, started: t() - 43, progress: known };
  await card.locator('.job-headline', { hasText: /^Round 1 of 3/ }).waitFor();
  job = { ...job, progress: { phase: 'testing', round: 2, rounds: 3 } };
  await card.locator('.job-headline', { hasText: /^Round 2 of 3/ }).waitFor();
  f = await cardFacts(page);
  spaced(f, 'running');
  const lead = '1 of 3 rounds done · 412 of 2,000 evaluations';
  check(f.figure === lead && f.valuetext === lead, `running figures: ${JSON.stringify(f)}`);
  check(/^\d+:\d\d of 10:00 time budget$/.test(f.clock), `running time label: ${f.clock}`);
  check(f.help === 'Results are saved to the ledger after each round. Stop keeps what has been tested.', `running help: ${f.help}`);

  // Stop: 'Stopping…', aria-disabled, focusable, inert.
  const stop = card.locator('button.stop');
  await stop.click();
  await page.waitForFunction(() => document.querySelector('.job-card button.stop').textContent === 'Stopping…');
  const st = await stop.evaluate((b) => { b.focus(); return { dis: b.getAttribute('aria-disabled'), focused: document.activeElement === b, native: b.disabled }; });
  check(st.dis === 'true' && st.focused && !st.native, `Stop while stopping: ${JSON.stringify(st)}`);
  await stop.click({ force: true });     // aria-disabled: Playwright would wait for it to be enabled
  await page.waitForTimeout(300);
  check(hits.cancel === 1, `${hits.cancel} cancel request(s) after two clicks`);
  await card.locator('.chip', { hasText: 'stopping' }).waitFor();
  f = await cardFacts(page);
  spaced(f, 'stopping');

  // Not updating: the notice, and the clock stands still.
  job = { ...job, status: 'running' };
  await page.waitForFunction(() => document.querySelector('.job-card button.stop').textContent === 'Stop');
  offline = true;
  await card.locator('.job-conn .warning.warn b', { hasText: 'Not updating' }).waitFor();
  const frozen = (await cardFacts(page)).clock;
  await page.waitForTimeout(3200);
  f = await cardFacts(page);
  check(f.clock === frozen, `the time figure moved while not updating: ${frozen} then ${f.clock}`);
  check((await card.getAttribute('data-state')) === 'disconnected', 'the card is not marked disconnected');
  spaced(f, 'not updating');
  offline = false;
  await page.waitForFunction(() => !document.querySelector('.job-card').hasAttribute('data-state'), null, { timeout: 15000 });
  check(await card.locator('.job-conn .warning').count() === 0, 'the notice stayed after the job could be read again');
  job = { ...job, status: 'cancelled', finished: t() };
  await card.locator('.chip', { hasText: 'cancelled' }).waitFor();
  await page.close();
}

/* The finished card at 768 px with promoted claims: the real job's result with staged rows. */
async function stagedResult(browser, jobId) {
  let real = null;
  if (jobId) {
    const tmp = await browser.newPage();
    const r = await tmp.request.get(`${BASE}/jobs/${jobId}`);
    real = r.ok() ? await r.json() : null;
    await tmp.close();
  }
  const base = real && real.result ? real.result : { goal: 'Staged goal', stopped_reason: 'rounds', rounds_run: 1, tested: 4,
    evaluations: 40, gate: 'pending-human-review', caveats: [], ledger: { counts: { total: 4, tested: 4, promoted: 3 } } };
  const claim = (domain, a, c) => ({ arms: [a], controls: [c], objective: 'quality', domain, replicates: null,
    arm_labels: ['naproxen'], control_labels: ['paracetamol'] });
  const row = (domain, oracle, p) => ({ statement: 's', p, holdout_p: 0.0004, effect: 0.24, round: 1, run_round: 1, domain,
    claim: claim(domain, 'COc1ccc2cc(C(C)C(=O)O)ccc2c1', 'CC(=O)Nc1ccc(O)cc1'), oracle });
  const ph = { name: 'stub', kind: 'placeholder', label: 'placeholder oracle: pseudo-random score', assumed: false };
  const he = { name: 'peptide', kind: 'heuristic', label: 'sequence heuristic', assumed: false };
  const result = { ...base, gate: 'pending-human-review', stopped_reason: 'rounds',
    promoted: [row('chemistry', ph, 0.006), row('biology', he, 0.002), row('chemistry', ph, 0.0009)],
    coverage: [{ domain: 'chemistry', objective: 'quality', tested: 2, promoted: 2, waiting: 0 },
      { domain: 'biology', objective: 'hydrophobicity', tested: 2, promoted: 1, waiting: 0 }] };
  const job = { id: 'st1', kind: 'research', status: 'done', created: Date.now() / 1000 - 9, started: Date.now() / 1000 - 8,
    finished: Date.now() / 1000 - 1, params: { goal: result.goal, rounds: 1, q: 0.1, domains: null, budget_evaluations: 40, budget_seconds: 60 }, result };
  const { page } = await stagedPage(browser, { width: 768, height: 1024 }, () => ({ job, offline: false, cancel: () => ({}) }));
  await page.goto(BASE + '/#research/st1');
  const card = page.locator('[data-screen="research"] .job-card');
  await card.locator('.promoted-table').waitFor();
  const facts = await page.evaluate(() => {
    const t = document.querySelector('.promoted-table');
    const head = document.querySelector('.job-card .job-actions a');
    const next = document.querySelector('.promoted-block .next-step a.btn');
    return { inner: t.scrollWidth - t.clientWidth, tr: getComputedStyle(t.querySelector('tbody tr')).display,
      head: head && [head.textContent, head.getAttribute('href')], next: next && [next.textContent, next.getAttribute('href')],
      sideways: document.documentElement.scrollWidth - window.innerWidth };
  });
  check(facts.inner <= 1 && facts.tr === 'block', `the promoted table at 768 px is not stacked: ${JSON.stringify(facts)}`);
  check(facts.sideways <= 1, `the page scrolls sideways at 768 px: ${facts.sideways}`);
  check(facts.head && facts.head[0] === 'Review in ledger', `header link: ${JSON.stringify(facts.head)}`);
  check(facts.next && facts.next[0] === 'Review these 3 claims' && facts.next[1] === (facts.head && facts.head[1]),
    `next step under the table: ${JSON.stringify(facts.next)} (header ${JSON.stringify(facts.head)})`);
  await page.close();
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
    // A small job can finish within a poll, and the line clears when it does: record every text.
    await page.evaluate(() => {
      const st = document.querySelector('[data-screen="research"] .form-actions [role=status]');
      window.__statusTexts = [];
      new MutationObserver(() => window.__statusTexts.push(st.textContent)).observe(st, { childList: true, characterData: true, subtree: true });
    });
    await form.locator('button[type=submit]').click();
    await page.waitForFunction(() => window.__statusTexts.some((t) => /^Submitted job /.test(t)));
    jobId = (await page.evaluate(() => window.__statusTexts.find((t) => /^Submitted job /.test(t)))).replace(/^Submitted job /, '').trim();
    check(/^[\w-]+$/.test(jobId), `job id from the status line: ${jobId}`);
    check((await page.evaluate(() => location.hash)) === `#research/${jobId}`, `address after submit: ${await page.evaluate(() => location.hash)}`);
    // The card's id is filled by the first GET /jobs/<id>, which can answer after the status line.
    const shown = await page.waitForFunction((id) => {
      const n = document.querySelector('[data-screen="research"] .card[tabindex="-1"] .id');
      return n && n.textContent === id;
    }, jobId, { timeout: 15000 }).then(() => true, () => false);
    check(shown, 'the card does not show the submitted job');
    // Scrolled to the top (the scroll may be smooth) and focused.
    const atTop = await page.waitForFunction(() => {
      const c = document.querySelector('[data-screen="research"] .card[tabindex="-1"]');
      return c && document.activeElement === c && atTopOf(c);
    }, null, { timeout: 5000 }).then(() => true, () => false);
    check(atTop, 'after Start research the job card is not at the top of the viewport with focus');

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
    const row = scr.locator(`ul.jobs li.job-row[data-job="${jobId}"]`);
    await row.locator('.chip', { hasText: /^(done|error)$/ }).waitFor({ timeout: 15000 });
    check((await row.getAttribute('aria-current')) === 'true', 'the row of the job on the card is not aria-current');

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
    await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
    await row.locator('button[data-action="open"]').click();
    const top = await page.waitForFunction(() => {
      const c = document.querySelector('[data-screen="research"] .card[tabindex="-1"]');
      return c && atTopOf(c);
    }, null, { timeout: 5000 }).then(() => true, () => false);
    check(top, 'Open does not scroll the job card to the top of the viewport');
    await page.close();

    await stagedStates(browser);
    await stagedResult(browser, jobId);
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
  console.log('ok: submit, deep link, live list, re-run, open, staged live states, stacked promoted table');
}

main().catch((e) => {
  console.log([...problems, e && e.stack ? e.stack : String(e)].join('\n'));
  process.exit(2);
});
