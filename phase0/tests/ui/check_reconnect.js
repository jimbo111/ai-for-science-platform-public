/* Outage recovery and restart notice in a real browser (run by tests/test_ui_playwright.py).

   - On the Research screen, with every API request aborted (page.route), a /livez probe (raised by
     a visibilitychange) shows the unreachable banner, and the Research domains fail to load.
   - With routing restored and nothing else done, the banner is hidden within 7 s (the 5 s probe),
     'Reconnected to the server' shows, the chip is refreshed, the Research domains load again, and
     the page was not reloaded (a marker on window survives and the typed goal is kept).
   - With X-Server-Started changed on /livez and /health, a visibilitychange shows the restart
     notice.
   - A second outage: the banner sticks to the top of the viewport while the page scrolls; its
     'Try now' button probes at once (the banner stays while the server is still away, and the
     button is usable again), and once the server is back a click hides the banner within 1.5 s.
   Fails (exit 1) on any of these or on an uncaught page error. Base URL: AISCI_UI_URL. Needs the
   `playwright` package on NODE_PATH. */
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
      // The aborted requests we stage are logged by the browser as failed loads; nothing else may be.
      if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) problems.push(`console error: ${m.text()}`);
    });

    let offline = false;
    let restartedAs = '';                   // when set, /livez and /health carry this X-Server-Started
    const seen = [];                        // API paths requested while online, in order
    await page.route('**/*', async (route) => {
      const path = new URL(route.request().url()).pathname;
      const isApi = path !== '/' && !path.startsWith('/static/');
      if (isApi && offline) return route.abort('connectionrefused');
      if (isApi) seen.push(path);
      if (restartedAs && (path === '/livez' || path === '/health')) {
        const resp = await route.fetch();
        return route.fulfill({ response: resp, headers: { ...resp.headers(), 'x-server-started': restartedAs } });
      }
      return route.continue();
    });

    await page.goto(BASE + '/#research');
    const scr = page.locator('[data-screen="research"]');
    await scr.locator('h1').waitFor();
    await scr.locator('input[name=domains]').first().waitFor();
    await page.waitForFunction(() => document.querySelector('#status-chip').textContent === 'demo mode (no model)');
    const goal = scr.locator('textarea').first();
    await goal.fill('A goal typed before the outage');
    await page.evaluate(() => { window.__notReloaded = true; });
    const banner = page.locator('#banner');
    const notice = page.locator('#notice');
    const visibility = () => page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));

    // 1. Outage: the probe finds no server; the banner shows. Re-showing Research fails its domains.
    offline = true;
    await visibility();
    await banner.waitFor({ state: 'visible' });
    await page.evaluate(() => { location.hash = '#ask'; });
    await page.locator('[data-screen="ask"] h1').waitFor();
    await page.evaluate(() => { location.hash = '#research'; });
    await scr.locator('.error').first().waitFor();
    // The past-jobs list and the domains fail separately, in either order: wait for the domains.
    await page.waitForFunction(() => !document.querySelector('[data-screen="research"] input[name=domains]'), null, { timeout: 5000 })
      .catch(() => {});
    check(await scr.locator('input[name=domains]').count() === 0, 'domains still listed while the server is unreachable');

    // 2. Recovery with no user action: the 5 s probe hides the banner within 7 s.
    seen.length = 0;
    offline = false;
    const t0 = Date.now();
    await banner.waitFor({ state: 'hidden', timeout: 7000 }).catch(() => {});
    const took = Date.now() - t0;
    check(await banner.isHidden(), `banner still visible ${took} ms after the server came back`);
    check(seen.includes('/livez'), `no /livez probe after recovery: ${seen.join(', ')}`);
    await page.waitForFunction(() => /Reconnected to the server/.test(document.querySelector('#notice').textContent), null, { timeout: 2000 })
      .catch(async () => problems.push(`no reconnect notice: "${await notice.textContent()}"`));
    await page.waitForFunction(() => document.querySelector('#status-chip').textContent === 'demo mode (no model)', null, { timeout: 5000 })
      .catch(() => {});
    check(await page.locator('#status-chip').textContent() === 'demo mode (no model)', `chip after recovery: ${await page.locator('#status-chip').textContent()}`);
    check(seen.includes('/health'), `health not reloaded after recovery: ${seen.join(', ')}`);
    await scr.locator('input[name=domains]').first().waitFor({ timeout: 7000 }).catch(() => {});
    check(await scr.locator('input[name=domains]').count() > 0, 'Research domains did not reload after recovery');
    check(seen.includes('/domains'), `/domains not requested after recovery: ${seen.join(', ')}`);
    check(await page.evaluate(() => window.__notReloaded === true), 'the page was reloaded');
    check(await goal.inputValue() === 'A goal typed before the outage', 'the typed goal was lost');
    await notice.waitFor({ state: 'hidden', timeout: 5000 }).catch(() => problems.push('the reconnect notice did not clear itself'));

    // 3. Restart: a new X-Server-Started on the next answer shows the restart notice.
    restartedAs = '1.000';
    await visibility();
    await page.waitForFunction(() => /The server restarted/.test(document.querySelector('#notice').textContent), null, { timeout: 5000 })
      .catch(() => problems.push('no restart notice after X-Server-Started changed'));
    check(await banner.isHidden(), 'banner shown after a restart with no outage');
    restartedAs = '';

    // 4. Try now, and the banner stays in view.
    offline = true;
    await visibility();
    await banner.waitFor({ state: 'visible' });
    check(/Cannot reach the server/.test(await banner.textContent()), `banner text: ${await banner.textContent()}`);
    await page.evaluate(() => window.scrollTo(0, 400));
    const top = await page.evaluate(() => Math.round(document.getElementById('banner').getBoundingClientRect().top));
    check(top === 0, `the banner is not stuck to the top while the page scrolls (top ${top})`);
    const retry = page.locator('#banner-retry');
    seen.length = 0;
    await retry.click();
    await page.waitForFunction(() => !document.getElementById('banner-retry').disabled, null, { timeout: 3000 })
      .catch(() => problems.push('Try now stayed disabled after a failed probe'));
    check(await banner.isVisible(), 'the banner went away while the server is still unreachable');
    offline = false;
    const t1 = Date.now();
    await retry.click();
    await banner.waitFor({ state: 'hidden', timeout: 1500 }).catch(() => {});
    check(await banner.isHidden(), `Try now did not hide the banner (${Date.now() - t1} ms)`);
    check(seen.includes('/livez'), `Try now sent no probe: ${seen.join(', ')}`);
  } finally {
    await browser.close();
  }
}

main().then(() => {
  if (problems.length) {
    console.error(problems.join('\n'));
    process.exit(1);
  }
  console.log('reconnect: ok');
}, (err) => {
  console.error(err && err.stack ? err.stack : err);
  if (problems.length) console.error(problems.join('\n'));
  process.exit(1);
});
