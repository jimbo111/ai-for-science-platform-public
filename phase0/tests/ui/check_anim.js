/* Lottie mount checks in a real browser (run by tests/test_ui_playwright.py).

   The script serves aiscience/web/ under /static/ and tests/ui/fixtures/anim.html from its own
   node http server, every response with a strict Content-Security-Policy (script-src 'self', no
   'unsafe-eval', no 'unsafe-inline'), so the checks do not depend on any route of the app; the
   AISCI_UI_URL the runner passes is not used. The fixture page mounts the seven animations with
   js/anim.js (mountAnim).

   1. The CSP is enforced (an inline script on a control page is blocked and reported).
   2. Each of the seven mounts renders an svg; the player script is requested once; a looping
      animation advances; there are no securitypolicyviolation events, page errors, console errors
      or requests to any other origin; setState('retrying') stops research-loop on a rest frame
      and marks the host; calls made before the player has loaded are applied when it arrives;
      an unknown animation leaves its host empty.
   3. With reduced motion emulated every animation stands on its file's static frame and does not
      advance over 500 ms; switching the setting off resumes a looping animation and switching it
      back parks it again, live.
   4. With the player request aborted every host stays empty, no page error is raised and nothing
      but the browser's own failed-load line is logged.
   5. destroy() (called twice) unregisters every animation, empties the hosts and leaves no
      requestAnimationFrame loop running.

   Needs the `playwright` package on NODE_PATH. */
'use strict';

const fs = require('fs');
const http = require('http');
const path = require('path');
const { chromium } = require('playwright');

const WEB = path.resolve(__dirname, '..', '..', 'aiscience', 'web');
const FIXTURE = path.join(__dirname, 'fixtures', 'anim.html');
const SLUGS = ['scan-rows', 'ask-grounding', 'research-loop', 'outcome-promoted', 'outcome-unsupported',
  'outcome-refuted', 'empty-ledger'];
const META = Object.fromEntries(SLUGS.map((s) => [s, JSON.parse(fs.readFileSync(path.join(WEB, 'anim', s + '.json'), 'utf8')).meta]));
const CSP = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; base-uri 'none'";
const TYPES = { '.js': 'text/javascript', '.json': 'application/json', '.css': 'text/css', '.html': 'text/html' };

// The fixture's module: one mount per host; the handles go on window for the checks.
const DRIVER = `import { mountAnim } from '/static/js/anim.js';
window.__mountAnim = mountAnim;
window.__handles = {};
for (const host of document.querySelectorAll('[data-slug]')) {
  window.__handles[host.dataset.slug] = mountAnim(host, host.dataset.slug);
}
`;
const CONTROL = '<!doctype html><html><head><meta charset="utf-8"></head><body><script>window.__inline = 1;</script></body></html>';

// Runs in every page before its own scripts (through the browser protocol, so the CSP does not
// apply): records CSP violations and counts requestAnimationFrame calls.
function instrument() {
  window.__violations = [];
  document.addEventListener('securitypolicyviolation', (e) => {
    window.__violations.push(`${e.violatedDirective} ${e.blockedURI || 'inline'}`);
  });
  window.__raf = 0;
  const raf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (fn) => { window.__raf += 1; return raf(fn); };
}

const problems = [];
function check(cond, msg) { if (!cond) problems.push(msg); }

function serve(req, res) {
  const url = new URL(req.url, 'http://x');
  let body = null;
  let type = 'text/plain';
  if (url.pathname === '/fixture/anim.html') { body = fs.readFileSync(FIXTURE); type = TYPES['.html']; }
  else if (url.pathname === '/fixture/anim-fixture.js') { body = DRIVER; type = TYPES['.js']; }
  else if (url.pathname === '/fixture/control.html') { body = CONTROL; type = TYPES['.html']; }
  else if (url.pathname.startsWith('/static/')) {
    const file = path.resolve(WEB, decodeURIComponent(url.pathname.slice('/static/'.length)));
    if (file.startsWith(WEB + path.sep) && fs.existsSync(file) && fs.statSync(file).isFile()) {
      body = fs.readFileSync(file);
      type = TYPES[path.extname(file)] || 'application/octet-stream';
    }
  }
  if (body == null) { res.writeHead(404, { 'Content-Security-Policy': CSP }); res.end(); return; }
  res.writeHead(200, { 'Content-Type': type + '; charset=utf-8', 'Content-Security-Policy': CSP, 'Cache-Control': 'no-store' });
  res.end(body);
}

/* A page on the fixture with its problem collectors. opts: {reducedMotion, abortPlayer}. */
async function openFixture(browser, base, label, opts = {}) {
  const ctx = await browser.newContext({ reducedMotion: opts.reducedMotion || 'no-preference' });
  const seen = { errors: [], console: [], offOrigin: [], player: 0 };
  await ctx.route('**/*', (route) => {
    const u = route.request().url();
    if (!u.startsWith(base + '/')) { seen.offOrigin.push(u); return route.abort(); }
    if (u.endsWith('/static/vendor/lottie_light.min.js')) {
      seen.player += 1;
      if (opts.abortPlayer) return route.abort();
    }
    return route.continue();
  });
  await ctx.addInitScript(instrument);
  const page = await ctx.newPage();
  page.setDefaultTimeout(15000);
  page.on('pageerror', (e) => seen.errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') seen.console.push(m.text()); });
  await page.goto(base + '/fixture/anim.html');
  await page.waitForFunction(() => window.__handles && Object.keys(window.__handles).length === 7);
  const done = async () => {
    const v = await page.evaluate(() => window.__violations);
    check(v.length === 0, `${label}: CSP violations ${JSON.stringify(v)}`);
    check(seen.errors.length === 0, `${label}: page errors ${JSON.stringify(seen.errors)}`);
    check(seen.offOrigin.length === 0, `${label}: requests off the origin ${JSON.stringify(seen.offOrigin)}`);
    await ctx.close();
  };
  return { page, seen, done };
}

const frames = (page) => page.evaluate(() => Object.fromEntries(window.lottie.getRegisteredAnimations()
  .map((a) => [a.wrapper.dataset.slug || a.wrapper.id, { frame: a.currentFrame, paused: a.isPaused }])));
const allRendered = (page) => page.waitForFunction(
  () => [...document.querySelectorAll('[data-slug]')].every((h) => h.querySelector('svg')));

async function main() {
  const server = http.createServer(serve);
  await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
  const base = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  try {
    // ---- 1: the header CSP is enforced (so the checks below are not vacuous) ----
    {
      const ctx = await browser.newContext();
      await ctx.addInitScript(instrument);
      const page = await ctx.newPage();
      await page.goto(base + '/fixture/control.html');
      await page.waitForTimeout(100);
      const r = await page.evaluate(() => ({ ran: window.__inline === 1, v: window.__violations }));
      check(!r.ran && r.v.some((x) => x.startsWith('script-src')), `CSP not enforced: inline script ran=${r.ran}, violations ${JSON.stringify(r.v)}`);
      await ctx.close();
    }

    // ---- 2: normal motion ----
    {
      const { page, seen, done } = await openFixture(browser, base, 'motion');
      await allRendered(page);
      const sizes = await page.evaluate(() => [...document.querySelectorAll('[data-slug]')].map((h) => {
        const r = h.querySelector('svg').getBoundingClientRect();
        return [h.dataset.slug, Math.round(r.width), Math.round(r.height)];
      }));
      for (const [slug, w, h] of sizes) check(w > 0 && w === h, `${slug}: svg is ${w}x${h}`);
      check(seen.player === 1, `the player script was requested ${seen.player} times, expected once`);
      const f0 = await frames(page);
      check(Object.keys(f0).length === 7, `registered animations: ${Object.keys(f0)}`);
      await page.waitForTimeout(300);
      const f1 = await frames(page);
      check(f1['ask-grounding'] && f1['ask-grounding'].frame !== f0['ask-grounding'].frame && !f1['ask-grounding'].paused,
        `ask-grounding does not advance (${JSON.stringify([f0['ask-grounding'], f1['ask-grounding']])})`);

      // setState('retrying'): research-loop stops on a rest frame and the host is marked.
      await page.evaluate(() => window.__handles['research-loop'].setState('retrying'));
      const st = await page.evaluate(() => {
        const host = document.querySelector('[data-slug="research-loop"]');
        const a = window.lottie.getRegisteredAnimations().find((x) => x.wrapper === host);
        return { state: host.dataset.state, frame: a.currentFrame, paused: a.isPaused };
      });
      check(st.state === 'retrying' && st.paused && META['research-loop'].rest_frames.includes(st.frame),
        `research-loop after setState('retrying'): ${JSON.stringify(st)}`);
      await page.waitForTimeout(200);
      const st2 = await page.evaluate(() => window.lottie.getRegisteredAnimations()
        .find((x) => x.wrapper.dataset.slug === 'research-loop').currentFrame);
      check(st2 === st.frame, `research-loop moved while retrying (${st.frame} -> ${st2})`);
      await page.evaluate(() => window.__handles['research-loop'].setState('running'));
      await page.waitForTimeout(200);
      const st3 = await page.evaluate(() => window.lottie.getRegisteredAnimations()
        .find((x) => x.wrapper.dataset.slug === 'research-loop').currentFrame);
      check(st3 !== st.frame, 'research-loop does not play again after setState(\'running\')');

      // Calls made before the file has loaded are kept; an unknown slug leaves its host empty.
      await page.evaluate(() => {
        for (const [id, slug] of [['late', 'scan-rows'], ['missing', 'no-such-animation']]) {
          const h = document.createElement('span');
          h.className = 'lx lx-20';
          h.id = id;
          document.getElementById('hosts').append(h);
          window.__handles[id] = window.__mountAnim(h, slug);
        }
        window.__handles.late.goToAndStop(10);
      });
      await page.waitForFunction(() => document.querySelector('#late svg'));
      await page.waitForTimeout(150);
      const late = await page.evaluate(() => {
        const a = window.lottie.getRegisteredAnimations().find((x) => x.wrapper.id === 'late');
        return { frame: a.currentFrame, paused: a.isPaused, missing: document.getElementById('missing').childNodes.length };
      });
      check(late.frame === 10 && late.paused, `a goToAndStop(10) made before loading was not applied: ${JSON.stringify(late)}`);
      check(late.missing === 0, 'the host of an unknown animation is not empty');
      // The 404 of the unknown file is the browser's own line; nothing else may be logged.
      const logged = seen.console.filter((t) => !/Failed to load resource/.test(t));
      check(logged.length === 0, `motion: console ${JSON.stringify(logged)}`);

      // ---- 5: destroy() ----
      await page.evaluate(() => { for (const h of Object.values(window.__handles)) { h.destroy(); h.destroy(); } });
      await page.waitForTimeout(100);
      const after = await page.evaluate(async () => {
        const before = window.__raf;
        await new Promise((r) => setTimeout(r, 400));
        return {
          registered: window.lottie.getRegisteredAnimations().length,
          svgs: document.querySelectorAll('#hosts svg').length,
          states: document.querySelectorAll('#hosts [data-state]').length,
          raf: window.__raf - before,
        };
      });
      check(after.registered === 0, `${after.registered} animations still registered after destroy()`);
      check(after.svgs === 0 && after.states === 0, `hosts not emptied by destroy(): ${JSON.stringify(after)}`);
      check(after.raf === 0, `requestAnimationFrame still called ${after.raf} times in 400 ms after destroy()`);
      await done();
    }

    // ---- 3: reduced motion, and a live change of the setting ----
    {
      const { page, seen, done } = await openFixture(browser, base, 'reduced', { reducedMotion: 'reduce' });
      await allRendered(page);
      await page.waitForTimeout(50);
      const r0 = await frames(page);
      await page.waitForTimeout(500);
      const r1 = await frames(page);
      for (const slug of SLUGS) {
        const want = META[slug].static_frame;
        check(r0[slug] && r0[slug].frame === want, `reduced: ${slug} on frame ${r0[slug] && r0[slug].frame}, static frame ${want}`);
        check(r1[slug] && r1[slug].frame === want && r1[slug].paused, `reduced: ${slug} moved within 500 ms (${JSON.stringify(r1[slug])})`);
      }
      await page.emulateMedia({ reducedMotion: 'no-preference' });
      await page.waitForTimeout(300);
      const m = await frames(page);
      check(!m['scan-rows'].paused && m['scan-rows'].frame !== META['scan-rows'].static_frame,
        `scan-rows does not play after reduced motion is switched off (${JSON.stringify(m['scan-rows'])})`);
      await page.emulateMedia({ reducedMotion: 'reduce' });
      await page.waitForTimeout(100);
      const p = await frames(page);
      check(p['scan-rows'].paused && p['scan-rows'].frame === META['scan-rows'].static_frame,
        `scan-rows is not parked again when reduced motion is switched on (${JSON.stringify(p['scan-rows'])})`);
      check(seen.console.length === 0, `reduced: console ${JSON.stringify(seen.console)}`);
      await done();
    }

    // ---- 4: the player cannot be loaded ----
    {
      const { page, seen, done } = await openFixture(browser, base, 'no player', { abortPlayer: true });
      await page.waitForTimeout(800);
      const r = await page.evaluate(() => ({
        children: [...document.querySelectorAll('[data-slug]')].map((h) => h.childNodes.length),
        lottie: typeof window.lottie,
        scripts: document.querySelectorAll('script[src*="lottie_light"]').length,
      }));
      check(r.children.every((n) => n === 0), `no player: hosts are not empty (${r.children})`);
      check(r.lottie === 'undefined', `no player: window.lottie is ${r.lottie}`);
      check(seen.player === 1, `no player: the player script was requested ${seen.player} times, expected once`);
      const logged = seen.console.filter((t) => !/Failed to load resource/.test(t));
      check(logged.length === 0, `no player: console ${JSON.stringify(logged)}`);
      // The handles still answer.
      await page.evaluate(() => { for (const h of Object.values(window.__handles)) { h.play(); h.setState('retrying'); h.destroy(); h.destroy(); } });
      await done();
    }
  } finally {
    await browser.close();
    server.close();
  }
  if (problems.length) {
    console.log(problems.join('\n'));
    process.exit(1);
  }
  console.log('ok: CSP, seven mounts, reduced motion, missing player, destroy');
}

main().catch((e) => {
  console.log([...problems, e && e.stack ? e.stack : String(e)].join('\n'));
  process.exit(2);
});
