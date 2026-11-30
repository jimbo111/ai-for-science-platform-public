/* Research form validation in a real browser (run by tests/test_ui_playwright.py).

   - 0 in Seconds (inside the closed Budget details) and Start: the details opens, the field is
     :invalid and no POST /research is sent.
   - An empty Rounds field and 500000 oracle evaluations are blocked in the browser (no POST).
   - A 422 for budget_seconds (staged with page.route) marks that field with a message that uses
     its label, not 'budget_seconds'; editing the field clears it.
   - The Domains group is a fieldset with a legend and visible description text; the Budget summary
     shows the current values.
   Fails (exit 1) on any of these or on a console error or uncaught page error (the staged 422's
   failed-resource line excepted). Base URL: AISCI_UI_URL. Needs the `playwright` package on
   NODE_PATH. */
'use strict';

const { chromium } = require('playwright');

const BASE = process.env.AISCI_UI_URL;
const problems = [];
function check(cond, msg) { if (!cond) problems.push(msg); }

async function main() {
  if (!BASE) throw new Error('AISCI_UI_URL is not set');
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(30000);
    page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
    page.on('console', (m) => {
      if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) problems.push(`console error: ${m.text()}`);
    });
    let posts = 0;
    let stage422 = false;
    await page.route('**/research', async (route) => {
      if (route.request().method() !== 'POST') return route.continue();
      posts += 1;
      if (stage422) {
        return route.fulfill({ status: 422, contentType: 'application/json', body: JSON.stringify({ detail: [
          { loc: ['body', 'budget_seconds'], msg: 'Input should be less than or equal to 7200', type: 'less_than_equal' }] }) });
      }
      // No real job is started by this script.
      return route.fulfill({ status: 503, contentType: 'application/json', body: JSON.stringify({ detail: 'staged: not started' }) });
    });

    await page.goto(BASE + '/#research');
    const scr = page.locator('[data-screen="research"]');
    await scr.locator('h1').waitFor();
    await scr.locator('.checks input[name=domains]').first().waitFor({ state: 'attached' });
    const form = scr.locator('form');
    const details = form.locator('details');
    const setValue = (name, v) => form.evaluate((f, [n, val]) => {
      const i = f.querySelector(`[name="${n}"]`);
      i.value = val;
      i.dispatchEvent(new Event('input', { bubbles: true }));
    }, [name, v]);
    const fieldState = (name) => form.evaluate((f, n) => {
      const i = f.querySelector(`[name="${n}"]`);
      return { invalid: i.matches(':invalid'), message: i.validationMessage, open: i.closest('details') ? i.closest('details').open : null };
    }, name);
    const closeBudget = () => details.evaluate((d) => { d.open = false; });
    const start = () => form.locator('button[type=submit]').click();

    await form.locator('textarea[name=goal]').fill('Find candidates with high drug-likeness');

    // 1. A bad value inside the closed Budget details: it opens and the field is invalid; nothing sent.
    await closeBudget();
    await setValue('budget_seconds', '0');
    await start();
    await page.waitForTimeout(300);
    let s = await fieldState('budget_seconds');
    check(s.open === true, 'Budget details stayed closed over an invalid field');
    check(s.invalid, 'Seconds = 0 is not :invalid');
    check(posts === 0, `${posts} POST(s) sent with Seconds = 0`);
    await setValue('budget_seconds', '600');

    // 2. An empty Rounds field is not replaced by a default.
    await setValue('rounds', '');
    await start();
    await page.waitForTimeout(300);
    check((await fieldState('rounds')).invalid, 'an empty Rounds field is not :invalid');
    check(posts === 0, `${posts} POST(s) sent with Rounds empty`);
    await setValue('rounds', '1');

    // 3. More oracle evaluations than the server allows.
    await closeBudget();
    await setValue('budget_evaluations', '500000');
    await start();
    await page.waitForTimeout(300);
    s = await fieldState('budget_evaluations');
    check(s.invalid && s.open === true, `500000 evaluations: ${JSON.stringify(s)}`);
    check(posts === 0, `${posts} POST(s) sent with 500000 evaluations`);
    await setValue('budget_evaluations', '2000');

    // 4. Budget summary follows the values.
    await setValue('budget_evaluations', '12000');
    const summary = (await details.locator('summary').textContent()).trim();
    check(/^Budget: 12,000 evaluations, 600 s$/.test(summary), `Budget summary: ${summary}`);
    await setValue('budget_evaluations', '2000');

    // 5. A 422 from the server lands on the field it names, by label.
    stage422 = true;
    await closeBudget();
    await start();
    await scr.locator('.error').first().waitFor();
    s = await fieldState('budget_seconds');
    check(posts === 1, `${posts} POST(s) for one valid submit`);
    check(s.open === true, 'Budget details closed after a 422 on Seconds');
    check(s.invalid && /Seconds must be at most 7,200/.test(s.message) && !/budget_seconds/.test(s.message),
      `422 message on the field: ${JSON.stringify(s)}`);
    const err = await scr.locator('.error').first().textContent();
    check(!/budget_seconds/.test(err), `error box names the field id: ${err}`);
    await form.locator('input[name=budget_seconds]').fill('601');
    s = await fieldState('budget_seconds');
    check(!s.invalid && s.message === '', `editing the field did not clear the 422 message: ${JSON.stringify(s)}`);

    // 6. Domains: a fieldset with a legend and visible descriptions.
    const fs = form.locator('fieldset');
    check((await fs.locator('legend').textContent()).trim() === 'Domains', 'Domains legend missing');
    const help = fs.locator('.help').first();
    check(await help.isVisible() && (await help.textContent()).trim().length > 0, 'domain description is not visible');
  } finally {
    await browser.close();
  }
  if (problems.length) {
    console.log(problems.join('\n'));
    process.exit(1);
  }
  console.log('ok: research form validation, 422 on the field, domains fieldset, budget summary');
}

main().catch((e) => {
  console.log([...problems, e && e.stack ? e.stack : String(e)].join('\n'));
  process.exit(2);
});
