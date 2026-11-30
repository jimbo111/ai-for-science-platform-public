/* Routing and focus check of the web UI in a real browser (run by tests/test_ui_playwright.py).

   - The skip link moves focus to the visible screen's heading and leaves the hash alone.
   - A hash that names no screen is not shown as Ask silently: on first load the hash is rewritten
     to #ask, after a navigation it is rewritten to the screen still showing, and a dismissible
     notice says so. Object-prototype names (#constructor) are not screens either.
   - After a nav click focus is on the new screen's h1; on first load only Ask focuses its field.
   - '#name/arg' shows screen `name` (the argument goes to the screen's optional open(arg)); names
     ignore case ('#About'), '#hypothesise' is Hypothesize, and the address is rewritten to the
     screen's own name; an argument on a screen without open() is dropped from the address.
   Fails (exit 1) on any of these or on a console error or uncaught page error.
   Base URL: AISCI_UI_URL. Needs the `playwright` package on NODE_PATH. */
'use strict';

const { chromium } = require('playwright');

const BASE = process.env.AISCI_UI_URL;
const problems = [];
function check(cond, msg) { if (!cond) problems.push(msg); }

// What the page looks like right now: hash, visible screens, what has focus, the notice line.
const state = (page) => page.evaluate(() => {
  const a = document.activeElement;
  const scr = a && a.closest ? a.closest('[data-screen]') : null;
  const notice = document.querySelector('#notice');
  return {
    hash: location.hash,
    visible: [...document.querySelectorAll('.screen:not([hidden])')].map((n) => n.dataset.screen),
    active: a ? a.tagName.toLowerCase() + (a.name ? `[name=${a.name}]` : '') : null,
    activeScreen: scr ? scr.dataset.screen : null,
    notice: notice && !notice.hidden ? notice.textContent : null,
    current: [...document.querySelectorAll('.nav-list a[aria-current="page"]')].map((n) => n.dataset.route),
  };
});

async function fresh(browser, hash) {
  const page = await browser.newPage();
  page.setDefaultTimeout(30000);
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console error (${hash}): ${m.text()}`); });
  page.on('pageerror', (e) => problems.push(`page error (${hash}): ${e.message}`));
  await page.goto(BASE + '/' + hash);
  await page.locator('.screen:not([hidden]) h1').waitFor({ state: 'visible' });
  return page;
}

async function main() {
  if (!BASE) throw new Error('AISCI_UI_URL is not set');
  const browser = await chromium.launch();
  try {
    // 1. Skip link on #research: focus to the Research h1, hash unchanged, still on Research.
    let page = await fresh(browser, '#research');
    let s = await state(page);
    check(s.active !== 'textarea[name=goal]' && s.active !== 'input[name=goal]', `#research first load focused the form: ${s.active}`);
    await page.focus('a.skip');
    await page.keyboard.press('Enter');
    await page.waitForTimeout(100);
    s = await state(page);
    check(s.hash === '#research', `skip link changed the hash to ${s.hash}`);
    check(s.visible.join() === 'research', `skip link: visible screens ${s.visible}`);
    check(s.active === 'h1' && s.activeScreen === 'research', `skip link: focus on ${s.active} in ${s.activeScreen}`);
    check(s.notice === null, `skip link raised a notice: ${s.notice}`);

    // 2. Nav click: focus on the new screen's h1 (not its first field), also for a screen seen before.
    for (const route of ['library', 'ask', 'research']) {
      await page.click(`.nav-list a[data-route="${route}"]`);
      await page.locator(`[data-screen="${route}"] h1`).waitFor({ state: 'visible' });
      s = await state(page);
      check(s.active === 'h1' && s.activeScreen === route, `nav to #${route}: focus on ${s.active} in ${s.activeScreen}`);
      check(s.hash === `#${route}`, `nav to #${route}: hash ${s.hash}`);
    }

    // 3. Navigating to an unknown hash keeps the current screen and says so.
    await page.evaluate(() => { location.hash = '#nonsense'; });
    await page.locator('#notice:not([hidden])').waitFor();
    s = await state(page);
    check(s.visible.join() === 'research', `#nonsense after #research: visible ${s.visible}`);
    check(s.hash === '#research', `#nonsense after #research: hash ${s.hash}`);
    check(/There is no page "#nonsense"\. Showing Research instead\./.test(s.notice || ''), `#nonsense after #research: notice ${s.notice}`);
    // The notice is dismissible ...
    await page.click('#notice button');
    s = await state(page);
    check(s.notice === null, `notice still shown after Dismiss: ${s.notice}`);
    // ... and the next real navigation clears one left standing.
    await page.evaluate(() => { location.hash = '#bogus'; });
    await page.locator('#notice:not([hidden])').waitFor();
    await page.click('.nav-list a[data-route="library"]');
    await page.locator('[data-screen="library"] h1').waitFor({ state: 'visible' });
    s = await state(page);
    check(s.notice === null, `notice survived a navigation: ${s.notice}`);
    // showNotice (js/dom.js, the same module instance the app uses): a timed notice clears itself, a
    // stale dismiss() does not clear its replacement.
    const timed = await page.evaluate(async () => {
      const { showNotice } = await import('/static/js/dom.js');
      const box = document.querySelector('#notice');
      const first = showNotice('first');
      showNotice('second');
      first();
      const afterStale = box.hidden ? null : box.textContent;
      showNotice('Reconnected to the server', { timeout: 200 });
      const during = box.hidden ? null : box.textContent;
      await new Promise((r) => setTimeout(r, 500));
      return { afterStale, during, after: box.hidden ? null : box.textContent };
    });
    check(/^second/.test(timed.afterStale || ''), `a stale dismiss() cleared the newer notice: ${timed.afterStale}`);
    check(/^Reconnected/.test(timed.during || ''), `timed notice not shown: ${timed.during}`);
    check(timed.after === null, `timed notice still shown: ${timed.after}`);
    await page.close();

    // 4. First load on an unknown hash: Ask, hash rewritten to #ask, notice shown.
    for (const bad of ['#nonsense', '#main', '#constructor']) {
      page = await fresh(browser, bad);
      s = await state(page);
      check(s.visible.join() === 'ask', `${bad} first load: visible ${s.visible}`);
      check(s.hash === '#ask', `${bad} first load: hash ${s.hash}`);
      check(s.current.join() === 'ask', `${bad} first load: current nav ${s.current}`);
      check((s.notice || '').includes(`There is no page "${bad}". Showing Ask instead.`), `${bad} first load: notice ${s.notice}`);
      await page.close();
    }

    // 5. First load on #ask focuses the question field; on #library it focuses nothing in the form.
    page = await fresh(browser, '#ask');
    s = await state(page);
    check(s.active === 'textarea[name=question]', `#ask first load: focus on ${s.active}`);
    check(s.notice === null, `#ask first load raised a notice: ${s.notice}`);
    await page.close();
    page = await fresh(browser, '#library');
    s = await state(page);
    check(s.activeScreen === null, `#library first load: focus on ${s.active} in ${s.activeScreen}`);
    await page.close();

    // 6. Route arguments and the '#/name' spelling select the named screen, without a notice.
    for (const [hash, route] of [['#research/abc123', 'research'], ['#knowledge/promoted', 'knowledge'], ['#/library', 'library'], ['#', 'ask']]) {
      page = await fresh(browser, hash);
      s = await state(page);
      check(s.visible.join() === route, `${hash}: visible ${s.visible}`);
      check(s.current.join() === route, `${hash}: current nav ${s.current}`);
      check(s.notice === null, `${hash}: notice ${s.notice}`);
      await page.close();
    }

    // 7. Screen names ignore case and accept the British 'hypothesise'; the address is rewritten
    //    to the screen's own name, and an argument on a screen that takes none is dropped.
    for (const [hash, route, want] of [['#About', 'about', '#about'], ['#Library', 'library', '#library'],
      ['#hypothesise', 'hypothesize', '#hypothesize'], ['#library/anything', 'library', '#library'],
      ['#Research/abc123', 'research', '#research/abc123']]) {
      page = await fresh(browser, hash);
      s = await state(page);
      check(s.visible.join() === route, `${hash}: visible ${s.visible}`);
      check(s.hash === want, `${hash}: hash ${s.hash} (want ${want})`);
      check(s.notice === null, `${hash}: notice ${s.notice}`);
      await page.close();
    }
  } finally {
    await browser.close();
  }
  if (problems.length) {
    console.log(problems.join('\n'));
    process.exit(1);
  }
  console.log('ok: skip link, unknown hashes, focus on navigation, route arguments');
}

main().catch((e) => {
  console.log([...problems, e && e.stack ? e.stack : String(e)].join('\n'));
  process.exit(2);
});
