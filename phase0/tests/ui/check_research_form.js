/* Research form validation in a real browser (run by tests/test_ui_playwright.py).

   - The form has novalidate (no browser bubble): errors are inline under their fields.
   - 0 in Seconds (inside the closed Budget details) and Start: the details opens, the message
     sits under the field (aria-invalid, aria-describedby), the field has focus, the status line
     says 'Fix 1 field above.' and no POST /research is sent.
   - An empty goal, an empty Rounds field, q = 0.9 and no ticked domain at once: four messages
     (the domains one under the legend), focus on the goal, 'Fix 4 fields above.', nothing sent;
     editing a field clears its own message only.
   - 500000 oracle evaluations is blocked the same way.
   - A 422 for budget_seconds (staged with page.route) puts 'Seconds must be at most 7,200.' under
     that field, not 'budget_seconds'; editing the field clears it.
   - Domains are a fieldset of selectable cards with a legend and visible description text, a
     ticked card is outlined in the accent; each card's oracle is the shared oracle chip (dom.js
     oracleChip: a warn chip for the placeholder oracle), not a tag; the Budget summary shows the
     current values; the goal, the domains and the settings come in that order.
   - On a touch screen (pointer: coarse) the 'Enter starts' keyboard hint is not shown.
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
    // The inline message tied to the field, aria-invalid, whether its details is open, focus.
    const fieldState = (name) => form.evaluate((f, n) => {
      const i = f.querySelector(`[name="${n}"]`);
      const ids = String(i.getAttribute('aria-describedby') || '').split(/\s+/);
      const msg = ids.map((id) => document.getElementById(id)).find((m) => m && m.classList.contains('field-error'));
      return { invalid: i.getAttribute('aria-invalid') === 'true', message: msg ? msg.textContent : '',
        visible: Boolean(msg && msg.getBoundingClientRect().height > 0),
        open: i.closest('details') ? i.closest('details').open : null, focused: document.activeElement === i };
    }, name);
    const statusText = () => form.locator('.form-actions [role=status]').textContent();
    const closeBudget = () => details.evaluate((d) => { d.open = false; });
    const start = () => form.locator('button[type=submit]').click();

    check(await form.evaluate((f) => f.noValidate), 'the form does not have novalidate');
    // Order: goal, domains, settings, budget, actions.
    const order = await form.evaluate((f) => [...f.querySelectorAll('textarea[name=goal], fieldset, input[name=rounds], input[name=q], input[name=literature], details, button[type=submit]')]
      .map((n) => n.name || n.tagName.toLowerCase()));
    check(order.join() === 'goal,fieldset,rounds,q,literature,details,button', `form order: ${order}`);

    await form.locator('textarea[name=goal]').fill('Find candidates with high drug-likeness');

    // 1. A bad value inside the closed Budget details: it opens, the message is under the field.
    await closeBudget();
    await setValue('budget_seconds', '0');
    await start();
    await page.waitForTimeout(300);
    let s = await fieldState('budget_seconds');
    check(s.open === true, 'Budget details stayed closed over an invalid field');
    check(s.invalid && s.visible && s.message === 'The time budget must be a whole number of seconds from 1 to 7,200.',
      `Seconds = 0: ${JSON.stringify(s)}`);
    check(s.focused, 'the invalid Seconds field does not have focus');
    check((await statusText()) === 'Fix 1 field above.', `status after one error: ${await statusText()}`);
    check(posts === 0, `${posts} POST(s) sent with Seconds = 0`);
    await setValue('budget_seconds', '600');
    check(!(await fieldState('budget_seconds')).invalid, 'editing Seconds did not clear its message');

    // 2. Several errors at once, the domains one under the legend.
    await setValue('goal', '   ');
    await setValue('rounds', '');
    await setValue('q', '0.9');
    await form.evaluate((f) => { for (const b of f.querySelectorAll('input[name=domains]')) b.checked = false; });
    await start();
    await page.waitForTimeout(300);
    const many = await form.evaluate((f) => ({
      msgs: [...f.querySelectorAll('.field-error')].map((m) => m.textContent),
      domainsAfterLegend: (() => { const m = f.querySelector('fieldset .field-error'); return Boolean(m) && m.previousElementSibling.matches('legend + .help'); })(),
      active: document.activeElement && document.activeElement.name,
    }));
    check(many.msgs.join('|') === ['Enter a research goal.', 'Tick at least one domain.', 'Rounds must be a whole number from 1 to 20.',
      'Enter q between 0.001 and 0.5.'].join('|'), `messages: ${JSON.stringify(many.msgs)}`);
    check(many.domainsAfterLegend, 'the domains message is not under the legend');
    check(many.active === 'goal', `focus after several errors: ${many.active}`);
    check((await statusText()) === 'Fix 4 fields above.', `status after four errors: ${await statusText()}`);
    check(posts === 0, `${posts} POST(s) sent with four errors`);
    await setValue('rounds', '1');
    s = await fieldState('rounds');
    check(!s.invalid && (await fieldState('q')).invalid, 'an edit cleared the wrong message');
    await form.locator('input[name=domains]').first().check();
    check(await form.locator('fieldset .field-error').count() === 0, 'a tick did not clear the domains message');
    await setValue('q', '0.2');
    await form.locator('textarea[name=goal]').fill('Find candidates with high drug-likeness');

    // 3. More oracle evaluations than the server allows.
    await closeBudget();
    await setValue('budget_evaluations', '500000');
    await start();
    await page.waitForTimeout(300);
    s = await fieldState('budget_evaluations');
    check(s.invalid && s.open === true && /from 1 to 200,000/.test(s.message), `500000 evaluations: ${JSON.stringify(s)}`);
    check(posts === 0, `${posts} POST(s) sent with 500000 evaluations`);
    await setValue('budget_evaluations', '2000');

    // 4. Budget summary follows the values.
    await setValue('budget_evaluations', '12000');
    const summary = (await details.locator('summary').textContent()).trim();
    check(/^Budget: 12,000 evaluations, 600 s$/.test(summary), `Budget summary: ${summary}`);
    await setValue('budget_evaluations', '2000');

    // 5. A 422 from the server lands under the field it names, by label.
    stage422 = true;
    await closeBudget();
    await start();
    await page.waitForFunction(() => /Fix 1 field above/.test(document.querySelector('[data-screen="research"] .form-actions [role=status]').textContent));
    s = await fieldState('budget_seconds');
    check(posts === 1, `${posts} POST(s) for one valid submit`);
    check(s.open === true, 'Budget details closed after a 422 on Seconds');
    check(s.invalid && s.message === 'Seconds must be at most 7,200.' && s.focused, `422 message on the field: ${JSON.stringify(s)}`);
    check(await scr.locator('.error').count() === 0, 'a 422 on a field also showed an error box');
    await form.locator('input[name=budget_seconds]').fill('601');
    s = await fieldState('budget_seconds');
    check(!s.invalid && s.message === '', `editing the field did not clear the 422 message: ${JSON.stringify(s)}`);

    // 6. Domains: a fieldset with a legend and selectable cards with visible descriptions.
    const fs = form.locator('fieldset');
    check((await fs.locator('legend').textContent()).trim() === 'Domains to test', 'Domains legend missing');
    const card = fs.locator('label.domain-option').first();
    const desc = card.locator('.domain-desc');
    check(await desc.isVisible() && (await desc.textContent()).trim().length > 0, 'domain description is not visible');
    const look = await card.evaluate((c) => {
      const box = c.querySelector('input');
      box.checked = true;
      const on = getComputedStyle(c).borderTopColor;
      box.checked = false;
      const off = getComputedStyle(c).borderTopColor;
      box.checked = true;
      return { on, off };
    });
    check(look.on !== look.off, `a ticked card looks like an unticked one: ${JSON.stringify(look)}`);
    // The oracle on each card is the shared chip; the placeholder one carries the warn class.
    const oracles = await fs.locator('label.domain-option').evaluateAll((cards) => cards.map((c) => {
      const name = c.querySelector('input').value;
      const head = c.querySelector('.domain-head');
      const chip = head.querySelector('.chip');
      return { name, chip: Boolean(chip), warn: Boolean(chip && chip.classList.contains('chip-warn')), tag: Boolean(head.querySelector('.tag')) };
    }));
    for (const o of oracles) check(o.chip && !o.tag, `domain ${o.name}: the oracle is not the shared chip: ${JSON.stringify(o)}`);
    const domains = await (await page.request.get(BASE + '/domains')).json();
    for (const d of domains) {
      const o = oracles.find((x) => x.name === d.name);
      check(o && o.warn === (d.oracle_kind === 'placeholder'), `domain ${d.name} (${d.oracle_kind}): warn chip ${o && o.warn}`);
    }
    check(await form.locator('.enter-hint').isVisible(), 'the Enter hint is hidden with a mouse');

    // Touch screen: no keyboard hint.
    const touch = await browser.newContext({ hasTouch: true, viewport: { width: 390, height: 844 } });
    const tp = await touch.newPage();
    tp.on('pageerror', (e) => problems.push(`page error (touch): ${e.message}`));
    await tp.goto(BASE + '/#research');
    await tp.locator('[data-screen="research"] .enter-hint').waitFor({ state: 'attached' });
    const coarse = await tp.evaluate(() => matchMedia('(pointer: coarse)').matches);
    if (coarse) check(!(await tp.locator('[data-screen="research"] .enter-hint').isVisible()), 'the Enter hint shows on a touch screen');
    await touch.close();
  } finally {
    await browser.close();
  }
  if (problems.length) {
    console.log(problems.join('\n'));
    process.exit(1);
  }
  console.log('ok: research form order, inline errors, 422 on the field, domain cards and oracle chips, budget summary, touch hint');
}

main().catch((e) => {
  console.log([...problems, e && e.stack ? e.stack : String(e)].join('\n'));
  process.exit(2);
});
