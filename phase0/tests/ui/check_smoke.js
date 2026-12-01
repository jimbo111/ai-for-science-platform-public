/* Smoke check of the web UI in a real browser (run by tests/test_ui_playwright.py).

   Loads '/', visits all five screens through the nav links and checks each screen's h1 (and that
   #main names the screen in data-view, and the two nav group labels are not links), then runs
   one Ask and one Library search against the runner's 3-paper fixture corpus. Fails (exit 1) on
   any console error, uncaught page error, Content-Security-Policy violation, or request to another
   origin. Base URL: AISCI_UI_URL. Needs the `playwright` package on NODE_PATH. */
'use strict';

const { chromium } = require('playwright');

const BASE = process.env.AISCI_UI_URL;
const SCREENS = [['ask', 'Ask'], ['hypothesize', 'Hypothesize'], ['research', 'Research'],
  ['library', 'Library'], ['knowledge', 'Knowledge']];

const problems = [];   // everything that went wrong; printed on failure, including after an exception
function check(cond, msg) { if (!cond) problems.push(msg); }

async function main() {
  if (!BASE) throw new Error('AISCI_UI_URL is not set');
  const origin = new URL(BASE).origin;
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(30000);
    page.on('console', (m) => { if (m.type() === 'error') problems.push(`console error: ${m.text()}`); });
    page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
    page.on('request', (r) => {
      const u = new URL(r.url());
      if (!['data:', 'blob:'].includes(u.protocol) && u.origin !== origin) problems.push(`request to another origin: ${r.url()}`);
    });
    await page.addInitScript(() => {
      window.__csp = [];
      document.addEventListener('securitypolicyviolation', (e) => window.__csp.push(`${e.violatedDirective} ${e.blockedURI}`));
    });

    await page.goto(BASE + '/');
    // health.js filled the status chip: the module graph loaded and /health answered.
    await page.waitForFunction(() => document.querySelector('#status-chip').textContent !== 'connecting');
    check(await page.textContent('#status-chip') === 'demo mode (no model)', `status chip: ${await page.textContent('#status-chip')}`);
    check(/3 papers/.test(await page.textContent('#corpus-size')), `corpus size: ${await page.textContent('#corpus-size')}`);
    check(await page.locator('#banner').isHidden(), 'the API-unreachable banner is showing');
    const groups = await page.evaluate(() => [...document.querySelectorAll('.nav-list .nav-group')].map((g) => [g.textContent, g.querySelector('a') === null]));
    check(JSON.stringify(groups) === JSON.stringify([['Workspace', true], ['Reference', true]]), `nav group labels: ${JSON.stringify(groups)}`);

    for (const [route, title] of SCREENS) {
      await page.click(`.nav-list a[data-route="${route}"]`);
      const h1 = page.locator(`[data-screen="${route}"] h1`);
      await h1.waitFor({ state: 'visible' });
      check(await h1.textContent() === title, `#${route}: h1 is "${await h1.textContent()}"`);
      check(await page.title() === `${title} · AI for Science`, `#${route}: title is "${await page.title()}"`);
      check(await page.locator('.screen:not([hidden])').count() === 1, `#${route}: more than one screen visible`);
      check(await page.getAttribute(`.nav-list a[data-route="${route}"]`, 'aria-current') === 'page', `#${route}: nav link not current`);
      check(await page.getAttribute('#main', 'data-view') === route, `#${route}: #main data-view is ${await page.getAttribute('#main', 'data-view')}`);
    }
    // Screens that fetch on show have settled (domains, jobs, ledger, kg, corpus stats).
    await page.locator('[data-screen="research"] .checks input[name=domains]').first().waitFor({ state: 'attached' });
    await page.locator('[data-screen="knowledge"] .pending').first().waitFor({ state: 'detached' });

    // One Ask.
    await page.click('.nav-list a[data-route="ask"]');
    const ask = page.locator('[data-screen="ask"]');
    await ask.locator('textarea[name=question]').fill('How does Bayesian optimization improve catalyst yield?');
    await ask.locator('button[type=submit]').click();
    await ask.locator('.answer, .error').first().waitFor();
    check(await ask.locator('.error').count() === 0, `Ask failed: ${await ask.locator('.error').allTextContents()}`);
    check((await ask.locator('.answer').textContent()).trim().length > 0, 'Ask: empty answer');
    check(await ask.locator('aside.trust').count() === 1, 'Ask: no trust panel');
    check(await ask.locator('ol.sources li').count() > 0, 'Ask: no sources listed');

    // One Library search.
    await page.click('.nav-list a[data-route="library"]');
    const lib = page.locator('[data-screen="library"]');
    await lib.locator('.corpus-summary b').first().waitFor();
    check(await lib.locator('.corpus-summary b').first().textContent() === '3', 'Library: the summary line does not start with 3 papers');
    await lib.locator('input[name=q]').fill('protein structure');
    await lib.locator('button[type=submit]').click();
    await lib.locator('.hit, .empty, .error').first().waitFor();
    const titles = await lib.locator('.hit h3').allTextContents();
    // The title is an external link whose screen-reader suffix is part of its text (dom.js extLink).
    check(titles.includes('Protein structure prediction with deep learning (opens in new tab)'),
      `Library search hits: ${JSON.stringify(titles)}`);

    await page.waitForLoadState('networkidle');
    for (const v of await page.evaluate(() => window.__csp)) problems.push(`CSP violation: ${v}`);
  } finally {
    await browser.close();
  }
  if (problems.length) {
    console.log(problems.join('\n'));
    process.exit(1);
  }
  console.log('ok: five screens, one Ask, one Library search');
}

main().catch((e) => {
  console.log([...problems, e && e.stack ? e.stack : String(e)].join('\n'));
  process.exit(2);
});
