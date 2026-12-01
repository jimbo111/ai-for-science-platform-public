/* Request states of the Ask form in a real browser (run by tests/test_ui_playwright.py).

   With page.route holding POST /ask back:
   - submit Q1, edit the field to Q2 and press Enter: the busy message shows and only one request
     was sent; the elapsed time changes between two samples; leaving the page asks for
     confirmation only while busy; on completion the heading names Q1 (the server's echo).
   - while a second request runs the first answer stays, marked stale and aria-busy;
   - a 500 on that request leaves the first answer in the DOM under the error box;
   - 'Stop waiting' re-enables the button, gives it focus and says the server may still finish;
   - after a click on Ask, focus is on the button again when the answer arrives;
   - a question of spaces only is not sent and 'Enter a question.' sits under the field
     (aria-invalid, aria-describedby) with no error box repeating it, the field has focus, and the
     next edit clears the inline message.
   Fails (exit 1) on any of these or on an uncaught page error; exits 0 as soon as all pass.
   Base URL: AISCI_UI_URL. Needs the `playwright` package on NODE_PATH. */
'use strict';

const { chromium } = require('playwright');

const BASE = process.env.AISCI_UI_URL;
const problems = [];
function check(cond, msg) { if (!cond) problems.push(msg); }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function main() {
  if (!BASE) throw new Error('AISCI_UI_URL is not set');
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(30000);
    page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
    page.on('console', (m) => {
      // A 500 we stage ourselves is logged by the browser as a failed resource load; nothing else may be.
      if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) problems.push(`console error: ${m.text()}`);
    });

    // How the next POST /ask is answered: 'delay' passes it to the server after `wait` ms,
    // 'fail' answers 500 after `wait` ms.
    let mode = { kind: 'delay', wait: 2500 };
    let posts = 0;
    await page.route('**/ask', async (route) => {
      if (route.request().method() !== 'POST') return route.continue();
      posts += 1;
      const m = mode;
      await sleep(m.wait);
      try {
        if (m.kind === 'fail') await route.fulfill({ status: 500, contentType: 'application/json', body: JSON.stringify({ detail: 'staged failure' }) });
        else await route.continue();
      } catch (_) { /* the page stopped waiting and the request is gone */ }
    });

    await page.goto(BASE + '/#ask');
    const scr = page.locator('[data-screen="ask"]');
    await scr.locator('h1').waitFor();
    const question = scr.locator('textarea[name=question]');
    const submit = scr.locator('button[type=submit]');
    const status = scr.locator('[role=status][aria-live=polite]');
    const clock = scr.locator('.elapsed');
    const unloadBlocked = () => page.evaluate(() => {
      const e = new Event('beforeunload', { cancelable: true });
      window.dispatchEvent(e);
      return e.defaultPrevented;
    });

    // 1. Busy: one request, busy message, ticking clock, unload guard; heading names Q1.
    check(!(await unloadBlocked()), 'beforeunload is guarded while idle');
    const Q1 = 'How does Bayesian optimization improve catalyst yield?';
    await question.fill(Q1);
    await submit.click();
    await page.waitForFunction(() => document.querySelector('[data-screen="ask"] [role=status]').textContent.startsWith('Working'));
    const t1 = await clock.textContent();
    await question.fill('What is protein structure prediction?');
    await question.press('Enter');
    check(/The previous request is still running/.test(await status.textContent()), `busy message: ${await status.textContent()}`);
    check(await submit.isDisabled(), 'submit is enabled while busy');
    check(await unloadBlocked(), 'beforeunload is not guarded while busy');
    await sleep(1300);
    const t2 = await clock.textContent();
    check(t1 !== t2, `elapsed text did not change: ${t1} then ${t2}`);
    await scr.locator('h2.result-head').waitFor();
    check(posts === 1, `${posts} requests sent for one question`);
    check((await scr.locator('h2.result-head').textContent()).includes(Q1), `heading: ${await scr.locator('h2.result-head').textContent()}`);
    check(/^Answer ready: \d+ sources?, (best match \d+\.\d\/10|grounding \d+%)/.test(await status.textContent()), `status after answer: ${await status.textContent()}`);
    check(!(await unloadBlocked()), 'beforeunload still guarded after the answer');

    // 2. Second request: the first answer is kept, stale and busy, then a 500 puts the error above it.
    mode = { kind: 'fail', wait: 1500 };
    await question.press('Enter');
    await scr.locator('.stale').waitFor();
    check(await scr.locator('.stale').getAttribute('aria-busy') === 'true', 'kept result is not aria-busy');
    check(await scr.locator('.stale h2.result-head').count() === 1, 'the kept result is not the previous answer');
    await scr.locator('.error').waitFor();
    check(await scr.locator('.stale').count() === 0, 'stale mark left after the failure');
    check((await scr.locator('h2.result-head').textContent()).includes(Q1), 'the first answer is gone after a failed re-ask');
    const above = await page.evaluate(() => {
      const err = document.querySelector('[data-screen="ask"] .error');
      const head = document.querySelector('[data-screen="ask"] h2.result-head');
      return Boolean(err.compareDocumentPosition(head) & Node.DOCUMENT_POSITION_FOLLOWING);
    });
    check(above, 'the error box is not above the kept result');
    check(/previous request/.test(await scr.textContent()), 'no line saying the result is from the previous request');

    // 3. Stop waiting re-enables the button.
    mode = { kind: 'delay', wait: 20000 };
    await question.press('Enter');
    await scr.locator('button.stop-waiting').waitFor({ state: 'visible' });
    await scr.locator('button.stop-waiting').click();
    check(!(await submit.isDisabled()), 'Stop waiting did not re-enable the button');
    check(/Stopped waiting/.test(await status.textContent()), `status after stop: ${await status.textContent()}`);
    check(await scr.locator('button.stop-waiting').isHidden(), 'Stop waiting still shown after stopping');
    check(await scr.locator('.error').count() === 0, 'stopping showed an error');
    const focusedSubmit = () => page.evaluate(() => document.activeElement === document.querySelector('[data-screen="ask"] button[type=submit]'));
    check(await focusedSubmit(), 'focus fell to the page body after Stop waiting (the button was hidden while focused)');

    // 4. A click on Ask disables the button while it has focus; when the answer arrives focus is
    //    back on the button, not on <body>.
    mode = { kind: 'delay', wait: 600 };
    await question.fill('What limits protein-ligand binding affinity prediction?');
    await submit.click();
    await page.waitForFunction(() => /^(Answer ready|Declined)/.test(document.querySelector('[data-screen="ask"] [role=status][aria-live=polite]').textContent));
    check(await focusedSubmit(), `focus after the answer: ${await page.evaluate(() => document.activeElement && document.activeElement.tagName)}`);

    // 5. Spaces only: nothing is sent, and the message says what to do.
    const before = posts;
    await question.fill('   ');
    await submit.click();
    await scr.locator('.field-error').waitFor();
    check(posts === before, 'a question of spaces was sent');
    check(await scr.locator('.error').count() === 0, 'spaces-only: an error box repeats the inline message');
    const inline = await page.evaluate(() => {
      const ta = document.querySelector('[data-screen="ask"] textarea[name=question]');
      const msg = document.querySelector('[data-screen="ask"] .field-error');
      return { invalid: ta.getAttribute('aria-invalid'), described: ta.getAttribute('aria-describedby') || '', id: msg && msg.id,
        text: msg && msg.textContent, focused: document.activeElement === ta, color: msg && getComputedStyle(msg).color };
    });
    check(inline.invalid === 'true' && inline.text === 'Enter a question.' && inline.described.split(' ').includes(inline.id),
      `spaces-only: no inline message under the field ${JSON.stringify(inline)}`);
    check(inline.focused, 'spaces-only: the question field does not have focus');
    await question.type('x');
    check(await scr.locator('.field-error').count() === 0 && await question.getAttribute('aria-invalid') === null,
      'the inline message stayed after an edit');
  } finally {
    await browser.close();
  }
}

main().then(() => {
  if (problems.length) {
    console.error(problems.join('\n'));
    process.exit(1);
  }
  console.log('request states: ok');
  // The route handler of step 3 is still sleeping out its 20 s delay, and its timer would keep node
  // alive that long after the browser is closed; nothing is left to check.
  process.exit(0);
}, (err) => {
  console.error(err && err.stack ? err.stack : err);
  if (problems.length) console.error(problems.join('\n'));
  process.exit(1);
});
