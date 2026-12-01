/* The Lottie animations on the real app's UI states, in a real browser with the server's CSP
   (run by tests/test_ui_playwright.py against the runner's server).

   0. While the ledger is empty (the runner's fresh data directory): Knowledge shows the
      empty-ledger animation; Research's first-run past-jobs text shows it on its last frame (it
      plays once per page session). With /static/vendor/* aborted, the five screens render the same
      text as with the player, no animation host takes any room and nothing is logged.
   1. Health: a /health held back 1.5 s shows scan-rows just before the 'connecting' chip, and the
      mark is gone once the chip is filled.
   2. Ask: a POST /ask held back 2.5 s shows scan-rows beside the status text after 300 ms (none
      before) and ask-grounding in the empty result area, both playing; both are gone, and no
      animation is registered, once the answer shows. An answer that comes at once mounts nothing.
   3. Research, with the job staged through page.route (POST /research, GET /jobs and
      GET /jobs/<id>), so the server's ledger stays as it was for the scripts that run later: a
      submitted job that is running shows research-loop (48 px) playing beside the progress text;
      once it is done the loop is gone and, since the card was open and the run promoted a claim, the
      promoted glyph plays once and stops on its last frame, the refuted glyph stands on its
      last frame and the zero unsupported count has no glyph. A fresh page on the finished job
      shows the glyphs on their last frame with no motion.
   4. Reduced motion: every animation mounted in steps 2 and 3 stands on its static frame
      (research-loop on its 'running' frame) and does not move.
   Throughout: no securitypolicyviolation event, no request to another origin, no page error and
   no console error (the one exception is the browser's own failed-load line for the aborted
   player).
   Base URL: AISCI_UI_URL. Needs the `playwright` package on NODE_PATH. */
'use strict';

const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const BASE = process.env.AISCI_UI_URL;
const WEB = path.resolve(__dirname, '..', '..', 'aiscience', 'web');
const META = Object.fromEntries(['scan-rows', 'ask-grounding', 'research-loop', 'outcome-promoted', 'outcome-unsupported',
  'outcome-refuted', 'empty-ledger'].map((s) => [s, JSON.parse(fs.readFileSync(path.join(WEB, 'anim', s + '.json'), 'utf8')).meta]));
const SCREENS = ['ask', 'hypothesize', 'research', 'library', 'knowledge'];
const QUESTION = 'How does Bayesian optimization improve catalyst yield?';

const problems = [];
function check(cond, msg) { if (!cond) problems.push(msg); }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Runs before the page's own scripts (through the browser protocol, so the CSP does not apply).
function instrument() {
  window.__violations = [];
  document.addEventListener('securitypolicyviolation', (e) => {
    window.__violations.push(`${e.violatedDirective} ${e.blockedURI || 'inline'}`);
  });
}

/* A page in its own context with the problem collectors. opts: {reducedMotion, noPlayer, label}. */
async function open(browser, hash, opts = {}) {
  const label = opts.label || hash;
  const origin = new URL(BASE).origin;
  const ctx = await browser.newContext({ reducedMotion: opts.reducedMotion || 'no-preference' });
  const seen = { errors: [], console: [], offOrigin: [] };
  await ctx.route('**/*', (route) => {
    const u = route.request().url();
    if (new URL(u).origin !== origin) { seen.offOrigin.push(u); return route.abort(); }
    if (opts.noPlayer && new URL(u).pathname.startsWith('/static/vendor/')) return route.abort();
    return route.fallback();
  });
  await ctx.addInitScript(instrument);
  const page = await ctx.newPage();
  page.setDefaultTimeout(30000);
  page.on('pageerror', (e) => seen.errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') seen.console.push(m.text()); });
  if (opts.before) await opts.before(page);
  await page.goto(BASE + '/' + hash);
  const close = async () => {
    const v = await page.evaluate(() => window.__violations).catch(() => []);
    check(v.length === 0, `${label}: CSP violations ${JSON.stringify(v)}`);
    check(seen.errors.length === 0, `${label}: page errors ${JSON.stringify(seen.errors)}`);
    check(seen.offOrigin.length === 0, `${label}: requests to another origin ${JSON.stringify(seen.offOrigin)}`);
    const logged = opts.noPlayer ? seen.console.filter((t) => !/Failed to load resource/.test(t)) : seen.console;
    check(logged.length === 0, `${label}: console errors ${JSON.stringify(logged)}`);
    await ctx.close();
  };
  return { page, close };
}

/* The registered animations: the slug is read from the host's place in the page. */
const anims = (page) => page.evaluate(() => {
  if (!window.lottie) return [];
  const slugOf = (h) => {
    if (h.closest('.ledger-totals')) return 'outcome:' + h.closest('.stat').querySelector('.l').textContent;
    if (h.closest('.empty')) return 'empty-ledger';
    if (h.closest('.card')) return 'research-loop';
    if (h.classList.contains('lx-20')) return 'scan-rows';
    return 'ask-grounding';
  };
  return window.lottie.getRegisteredAnimations().map((a) => ({ slug: slugOf(a.wrapper), frame: a.currentFrame,
    paused: a.isPaused, w: Math.round(a.wrapper.getBoundingClientRect().width) }));
});
const bySlug = (list, slug) => list.filter((a) => a.slug === slug);
/* Two samples 300 ms apart: [before, after]. */
async function twice(page) {
  const a = await anims(page);
  await sleep(300);
  return [a, await anims(page)];
}
const screenText = (page, key) => page.evaluate((k) => {
  const n = document.querySelector(`[data-screen="${k}"]`);
  // Clock times ('Updated 10:42:07') differ between two loads; nothing else may.
  return n ? n.innerText.replace(/\s+/g, ' ').replace(/\b\d{1,2}:\d{2}(:\d{2})?(\s?[AP]M)?/g, '<time>').trim() : null;
}, key);
async function showScreen(page, key) {
  await page.click(`.nav-list a[data-route="${key}"]`);
  await page.locator(`[data-screen="${key}"] h1`).waitFor({ state: 'visible' });
  // Data sections settle (domains, jobs, ledger, knowledge graph, corpus stats).
  await page.waitForFunction((k) => ![...document.querySelectorAll(`[data-screen="${k}"] .pending`)]
    .some((n) => /^Loading/i.test(n.textContent)), key);
  await sleep(400);
}

/* The staged job: page.route answers POST /research, GET /jobs and GET /jobs/<JOB_ID> from
   `state` ({status, posted}), so nothing reaches the server's ledger. GET /jobs lists the job only
   once `posted` is true (set when POST /research is answered): the Research screen shows any
   unfinished job from GET /jobs as soon as it loads, so a job listed before the submit would mount
   a card that the submit's card then replaces while the test samples it. The result promoted one
   claim this run; the whole ledger has 3 promoted, 0 unsupported and 2 refuted. */
const JOB_ID = 'anim-states-job';
function stagedJob(status) {
  const now = Date.now() / 1000;
  const job = { id: JOB_ID, kind: 'research', status, created: now - 5, started: now - 4,
    params: { goal: 'Find candidates with high predicted drug-likeness', rounds: 1, q: 0.2, budget_evaluations: 40, budget_seconds: 60, literature: false } };
  if (status !== 'done') return job;
  return { ...job, finished: now, result: { goal: job.params.goal, gate: 'pending-human-review', stopped_reason: 'rounds', rounds_run: 1,
    tested: 5, evaluations: 40,
    promoted: [{ claim: 'c1', statement: 'Candidate A scores higher on quality', p: 0.001, holdout_p: 0.01, effect: 0.2, round: 1, domain: 'chemistry' }],
    ledger: { counts: { total: 9, duplicate: 0, untestable: 0, designed: 0, tested: 5, supported: 0, unsupported: 0, refuted: 2, promoted: 3 } } } };
}
async function stageJob(page, state) {
  const json = (route, body) => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
  await page.route('**/research', (route) => {
    if (route.request().method() !== 'POST') return route.fallback();
    state.posted = true;
    return json(route, { job_id: JOB_ID });
  });
  await page.route(/\/jobs$/, (route) => (route.request().method() === 'GET'
    ? json(route, state.posted ? [stagedJob(state.status)] : []) : route.fallback()));
  await page.route(new RegExp(`/jobs/${JOB_ID}$`), (route) => json(route, stagedJob(state.status)));
}
const glyphCount = (page) => page.evaluate(() => document.querySelectorAll('[data-screen="research"] .ledger-totals .lx svg').length);

async function main() {
  if (!BASE) throw new Error('AISCI_UI_URL is not set');
  const browser = await chromium.launch();
  try {
    // ---- 0: the empty ledger, and the five screens without the player ----
    const ledger = await (await fetch(BASE + '/ledger')).json().catch(() => null);
    const emptyLedger = Boolean(ledger) && !((ledger.counts && ledger.counts.total) || (ledger.entries || []).length);
    const jobs = await (await fetch(BASE + '/jobs')).json().catch(() => []);
    if (emptyLedger && Array.isArray(jobs) && jobs.length === 0) {
      const { page, close } = await open(browser, '#knowledge', { label: 'empty ledger' });
      await page.locator('[data-screen="knowledge"] .empty .lx svg').waitFor();
      const k = bySlug(await anims(page), 'empty-ledger');
      check(k.length === 1 && k[0].w === 48, `knowledge: empty-ledger ${JSON.stringify(k)}`);
      await showScreen(page, 'research');
      await page.locator('[data-screen="research"] .empty .lx svg').waitFor();
      const [r0, r1] = await twice(page);
      const second = bySlug(r1, 'empty-ledger').filter((a) => a.paused && a.frame === META['empty-ledger'].static_frame);
      check(second.length >= 1 && bySlug(r0, 'empty-ledger').length === 2,
        `research: the second empty-ledger is not on its last frame: ${JSON.stringify(r1)}`);
      const texts = {};
      for (const key of SCREENS) { await showScreen(page, key); texts[key] = await screenText(page, key); }
      await close();

      const bare = await open(browser, '#ask', { noPlayer: true, label: 'no player' });
      for (const key of SCREENS) {
        await showScreen(bare.page, key);
        const t = await screenText(bare.page, key);
        check(t === texts[key], `no player: #${key} text differs\n  with: ${texts[key]}\n  without: ${t}`);
      }
      const room = await bare.page.evaluate(() => [...document.querySelectorAll('span.lx')].map((h) => {
        const r = h.getBoundingClientRect();
        return [r.width, r.height, h.childNodes.length];
      }));
      check(room.length >= 2 && room.every(([w, h, n]) => w === 0 && h === 0 && n === 0),
        `no player: animation hosts take room or hold content: ${JSON.stringify(room)}`);
      check(await bare.page.evaluate(() => typeof window.lottie) === 'undefined', 'no player: window.lottie is defined');
      await bare.close();
    } else {
      console.log('note: the ledger is not empty, so the empty-ledger and no-player checks were skipped');
    }

    // ---- 1: health while connecting ----
    {
      const { page, close } = await open(browser, '#ask', { label: 'health', before: (p) => p.route('**/health', async (route) => {
        await sleep(1500);
        await route.fallback();
      }) });
      await page.locator('.status .lx svg').waitFor();
      const at = await page.evaluate(() => {
        const h = document.querySelector('.status .lx');
        return { next: h.nextElementSibling && h.nextElementSibling.id, chip: document.getElementById('status-chip').textContent,
          aria: h.getAttribute('aria-hidden'), w: h.getBoundingClientRect().width };
      });
      check(at.next === 'status-chip' && at.chip === 'connecting' && at.aria === 'true' && at.w === 20,
        `health: scan-rows beside the connecting chip: ${JSON.stringify(at)}`);
      await page.waitForFunction(() => document.getElementById('status-chip').textContent !== 'connecting');
      await sleep(100);
      check(await page.locator('.status .lx').count() === 0, 'health: the mark stays after the chip was filled');
      await close();
    }

    // ---- 2: Ask, slow and fast ----
    const askFlow = async (reducedMotion) => {
      const label = `ask (${reducedMotion})`;
      const { page, close } = await open(browser, '#ask', { reducedMotion, label });
      await page.waitForFunction(() => document.getElementById('status-chip').textContent !== 'connecting');
      let mode = { wait: 2500, body: null };
      let saved = null;
      await page.route('**/ask', async (route) => {
        if (route.request().method() !== 'POST') return route.fallback();
        const m = mode;
        if (m.body) return route.fulfill({ status: 200, contentType: 'application/json', body: m.body });
        await sleep(m.wait);
        try {
          const r = await route.fetch();
          saved = await r.text();
          await route.fulfill({ response: r, body: saved });
        } catch (_) { /* the page stopped waiting */ }
      });
      const scr = page.locator('[data-screen="ask"]');
      await scr.locator('textarea[name=question]').fill(QUESTION);
      const t0 = Date.now();
      await scr.locator('button[type=submit]').click();
      await sleep(150);
      check(await scr.locator('.form-actions .lx').count() === 0, `${label}: scan-rows mounted before 300 ms`);
      await scr.locator('.form-actions .lx svg').waitFor();
      check(Date.now() - t0 >= 300, `${label}: scan-rows drawn after ${Date.now() - t0} ms`);
      await scr.locator('div.section > .ask-placeholder .lx-48 svg').waitFor();
      const ph = await page.evaluate(() => {
        const p = document.querySelector('[data-screen="ask"] .ask-placeholder');
        return { h: p.getBoundingClientRect().height, caption: p.querySelector('p').textContent };
      });
      check(ph.h >= 240 && ph.caption === 'Finding passages and checking each sentence against its source',
        `${label}: the waiting placeholder ${JSON.stringify(ph)}`);
      const host = await page.evaluate(() => {
        const h = document.querySelector('[data-screen="ask"] .form-actions .lx');
        return { aria: h.getAttribute('aria-hidden'), slot: h.nextElementSibling.getAttribute('role'), w: h.getBoundingClientRect().width };
      });
      check(host.aria === 'true' && host.slot === 'status' && host.w === 20, `${label}: scan-rows host ${JSON.stringify(host)}`);
      const [a0, a1] = await twice(page);
      for (const slug of ['scan-rows', 'ask-grounding']) {
        const [x] = bySlug(a0, slug);
        const [y] = bySlug(a1, slug);
        if (!x || !y) { check(false, `${label}: ${slug} is not registered (${JSON.stringify(a1)})`); continue; }
        if (reducedMotion === 'reduce') {
          check(x.paused && y.paused && x.frame === META[slug].static_frame && y.frame === x.frame,
            `${label}: ${slug} is not still on its static frame ${JSON.stringify([x, y])}`);
        } else {
          check(!y.paused && y.frame !== x.frame, `${label}: ${slug} does not play ${JSON.stringify([x, y])}`);
        }
      }
      await scr.locator('h2.result-head').waitFor();
      await sleep(100);
      check(await scr.locator('.lx').count() === 0, `${label}: an animation host stays after the answer`);
      check((await anims(page)).length === 0, `${label}: animations still registered after the answer: ${JSON.stringify(await anims(page))}`);
      // At once: no mark at all, not even for a frame.
      await page.evaluate(() => {
        window.__lx = 0;
        new MutationObserver((ms) => {
          for (const m of ms) for (const n of m.addedNodes) if (n.classList && n.classList.contains('lx')) window.__lx += 1;
        }).observe(document.querySelector('[data-screen="ask"]'), { childList: true, subtree: true });
      });
      mode = { body: saved };
      await scr.locator('button[type=submit]').click();
      await page.waitForFunction(() => /^Answer ready/.test(document.querySelector('[data-screen="ask"] .form-actions [role=status]').textContent));
      await sleep(500);
      check(await page.evaluate(() => window.__lx) === 0, `${label}: a fast answer mounted an animation`);
      await close();
    };
    await askFlow('no-preference');

    // ---- 3: a research job, running then done ----
    {
      const state = { status: 'running', posted: false };
      const { page, close } = await open(browser, '#research', { label: 'research', before: (p) => stageJob(p, state) });
      const scr = page.locator('[data-screen="research"]');
      const form = scr.locator('form');
      await scr.locator('.checks input[name=domains]').first().waitFor({ state: 'attached' });
      await form.locator('textarea[name=goal]').fill('Find candidates with high predicted drug-likeness');
      await form.locator('button[type=submit]').click();
      await scr.locator('.card .lx-48 svg').waitFor();
      const [r0, r1] = await twice(page);
      const [x] = bySlug(r0, 'research-loop');
      const [y] = bySlug(r1, 'research-loop');
      check(x && y && !y.paused && y.frame !== x.frame && y.w === 48, `research: research-loop does not play while running ${JSON.stringify([x, y])}`);
      const inLive = await page.evaluate(() => Boolean(document.querySelector('[data-screen="research"] .card .lx').closest('[aria-live]')));
      check(!inLive, 'research: the research-loop host is inside a live region');
      state.status = 'done';
      await scr.locator('.card .ledger-totals').waitFor();
      // Samples every 50 ms for 1.6 s: the promoted glyph moves once (150 ms delay, 24 frames at 24 fps) and stops.
      const samples = [];
      for (let i = 0; i < 32; i++) { samples.push(await anims(page)); await sleep(50); }
      const promoted = samples.map((l) => l.find((a) => a.slug === 'outcome:promoted')).filter(Boolean);
      const last = promoted[promoted.length - 1];
      check(promoted.some((a) => a.frame > 0 && a.frame < 23 && !a.paused), `research: the promoted glyph never played ${JSON.stringify(promoted.slice(0, 6))}`);
      check(last && last.paused && last.frame === 23, `research: the promoted glyph did not stop on its last frame ${JSON.stringify(last)}`);
      const end = samples[samples.length - 1];
      check(bySlug(end, 'research-loop').length === 0 && await scr.locator('.card .lx-48').count() === 0, 'research: research-loop stays on a finished job');
      const refuted = end.find((a) => a.slug === 'outcome:refuted (did not replicate)');
      check(refuted && refuted.paused && refuted.frame === 23 && samples.every((l) => {
        const r = l.find((a) => a.slug === refuted.slug);
        return !r || r.frame === 23;
      }), `research: the refuted glyph moved ${JSON.stringify(refuted)}`);
      check(!end.some((a) => a.slug === 'outcome:unsupported') && await glyphCount(page) === 2,
        `research: glyphs drawn: ${await glyphCount(page)} (${JSON.stringify(end)})`);
      // Only the two non-zero outcome cells hold a 24 px glyph, inline before the number, so every
      // number in the strip sits on one baseline.
      const boxes = await page.evaluate(() => [...document.querySelectorAll('[data-screen="research"] .ledger-totals .lx')].map((h) => Math.round(h.getBoundingClientRect().width)));
      check(boxes.length === 2 && boxes.every((w) => w === 24), `research: glyph boxes ${JSON.stringify(boxes)}`);
      const baselines = await page.evaluate(() => [...document.querySelectorAll('[data-screen="research"] .ledger-totals .stat .v')]
        .map((v) => Math.round(v.getBoundingClientRect().bottom)));
      check(new Set(baselines.slice(0, 4)).size === 1, `research: the numbers of the first ledger cells do not share a line ${JSON.stringify(baselines)}`);
      await close();
    }

    // The past job, in a fresh page: static glyphs only.
    const glyphs = async (reducedMotion) => {
      const label = `past job (${reducedMotion})`;
      const { page, close } = await open(browser, `#research/${JOB_ID}`, { reducedMotion, label,
        before: (p) => stageJob(p, { status: 'done', posted: true }) });
      await page.waitForFunction(() => document.querySelectorAll('[data-screen="research"] .ledger-totals .lx svg').length === 2);
      await sleep(300);
      const [g0, g1] = await twice(page);
      const outs = g1.filter((a) => a.slug.startsWith('outcome:'));
      check(outs.length === 2, `${label}: ${outs.length} glyphs for two non-zero outcome counts`);
      for (const a of outs) {
        const before = g0.find((b) => b.slug === a.slug);
        check(a.paused && a.frame === 23 && before && before.frame === 23 && a.w === 24, `${label}: ${a.slug} is not still on its last frame ${JSON.stringify([before, a])}`);
      }
      check(g1.every((a) => a.paused), `${label}: an animation is running ${JSON.stringify(g1)}`);
      await close();
    };
    await glyphs('no-preference');

    // ---- 4: reduced motion ----
    await askFlow('reduce');
    await glyphs('reduce');
    {
      const { page, close } = await open(browser, `#research/${JOB_ID}`, { reducedMotion: 'reduce', label: 'running (reduce)',
        before: (p) => stageJob(p, { status: 'running', posted: true }) });
      await page.locator('[data-screen="research"] .card .lx-48 svg').waitFor();
      const [x0, x1] = await twice(page);
      const [a] = bySlug(x0, 'research-loop');
      const [b] = bySlug(x1, 'research-loop');
      check(a && b && a.paused && b.paused && a.frame === META['research-loop'].static_frames.running && b.frame === a.frame,
        `running (reduce): research-loop is not still on its running frame ${JSON.stringify([a, b])}`);
      await close();
    }
  } finally {
    await browser.close();
  }
  if (problems.length) {
    console.log(problems.join('\n'));
    process.exit(1);
  }
  console.log('ok: empty ledger, no player, health, ask, research loop, glyphs, reduced motion');
}

main().catch((e) => {
  console.log([...problems, e && e.stack ? e.stack : String(e)].join('\n'));
  process.exit(2);
});
