/* Stylesheet checks in a real browser (run by tests/test_ui_playwright.py).

   1. Contrast, light and dark: every chip and badge class, the nav descriptions and the help text
      reach 4.5:1 against their own background; the placeholder reaches 4.5:1 against its field;
      input and button borders reach 3:1 against the field and against the page background.
   2. At 768x1024 the Ask answer column is at least 400 px wide (the trust panel moves below it).
   3. At 390 px the six nav links share one row, the status chip (a link to #about) is not
      underlined, the nav descriptions are hidden and the footer line is shown; at 1280 px the side
      bar scrolls instead of clipping. Step 5 covers every screen in SCREENS, About included.
   4. With forced colours active the Library bars keep a colour other than Canvas and a pressed
      filter chip has an outline.
   5. With the WCAG 1.4.12 text-spacing overrides at 320 px no screen scrolls sideways.
   6. The rules the UI modules rely on: .sr-only, #notice, .stale, the job badges on the warn
      palette, progress, fieldset/legend, .help, .examples, the cited passage, .sources li focus,
      and the Lottie host rules (.lx sizes, token fills, the retrying override, .empty with a host).
   7. A Library year chart of 45 years (built with the screen's own yearChart) does not scroll the
      page sideways at 320, 390 and 768 px.

   Markup that no screen renders yet is built inside the page for the check. Base URL:
   AISCI_UI_URL. Needs the `playwright` package on NODE_PATH. */
'use strict';

const { chromium } = require('playwright');

const BASE = process.env.AISCI_UI_URL;
const SCREENS = ['ask', 'hypothesize', 'research', 'library', 'knowledge', 'about'];
const QUESTION = 'How does Bayesian optimization improve catalyst yield?';

const problems = [];
function check(cond, msg) { if (!cond) problems.push(msg); }

/* Runs in the page: builds a fixture of the classes under test inside a fresh container. */
function buildFixture() {
  document.getElementById('css-fixture')?.remove();
  const box = document.createElement('div');
  box.id = 'css-fixture';
  box.innerHTML = `
    <div class="chips">
      <span class="chip">plain</span><span class="chip chip-muted">muted</span><span class="chip chip-ok">ok</span>
      <span class="chip chip-accent">accent</span><span class="chip chip-warn">warn</span><span class="chip chip-danger">danger</span>
      <span class="chip st-promoted">promoted</span><span class="chip st-supported">supported</span>
      <span class="chip st-unsupported">unsupported</span><span class="chip st-designed">designed</span>
      <span class="chip st-refuted">refuted</span><span class="chip st-running">running</span><span class="chip st-queued">queued</span>
      <span class="chip st-cancelling">cancelling</span><span class="chip st-cancelled">cancelled</span>
      <span class="chip st-interrupted">interrupted</span><span class="chip st-done">done</span><span class="chip st-error">error</span>
      <button type="button" aria-pressed="true" id="fx-pressed">all 3</button>
    </div>
    <ul class="nav-list"><li><a href="#ask"><span>Ask</span><span class="nav-desc" id="fx-desc">Cited answers</span></a></li>
      <li><a href="#ask" aria-current="page"><span>Now</span><span class="nav-desc" id="fx-desc-cur">Current page</span></a></li></ul>
    <label class="field"><span>Question</span><input type="text" id="fx-input" placeholder="e.g. a question"></label>
    <p class="help" id="fx-help">Help under a field.</p>
    <fieldset class="field" id="fx-fieldset"><legend id="fx-legend">Domains</legend><label><input type="checkbox"> quality</label></fieldset>
    <div id="notice" role="status">There is no page "#x". Showing Ask instead. <button type="button" class="link">Dismiss</button></div>
    <div class="stale" id="fx-stale">old answer</div>
    <span class="sr-only" id="fx-sr">screen reader text</span>
    <progress id="fx-progress" max="1" value="0.4"></progress>
    <div class="examples" id="fx-examples"><button type="button">Example one</button><button type="button">Example two</button></div>
    <ol class="sources"><li id="fx-src" tabindex="-1"><code>[S1]</code><span>A source</span><span class="rel muted">5.0/10</span>
      <details class="passage" id="fx-passage" open><summary>Show cited passage</summary><blockquote>The passage text.</blockquote></details></li></ol>
    <div class="empty" id="fx-empty"><span class="lx lx-96" aria-hidden="true"><svg viewBox="0 0 10 10">
      <g class="lx-accent"><path id="fx-lx-fill" fill="#000" d="M0 0h5v5z"/></g>
      <g class="lx-danger-stroke"><path id="fx-lx-stroke" stroke="#000" d="M0 0h5v5z"/></g></svg></span>The ledger is empty.</div>
    <span class="lx lx-20" data-state="retrying" id="fx-lx-retry" aria-hidden="true"><svg viewBox="0 0 10 10">
      <g class="lx-accent"><path id="fx-lx-retry-fill" fill="#000" d="M0 0h5v5z"/></g></svg></span>
    <span id="fx-canvas">x</span>`;
  // Through the CSSOM: the page's CSP drops style attributes parsed from markup.
  box.querySelector('#fx-canvas').style.background = 'Canvas';
  document.querySelector('main').append(box);
}

/* Runs in the page: contrast ratios for the fixture. Returns [{what, ratio, min}]. */
function measureContrast() {
  const rgb = (s) => {
    const m = s.match(/rgba?\(([^)]+)\)/);
    if (!m) return null;
    const p = m[1].split(/[ ,/]+/).filter(Boolean).map(Number);
    return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 };
  };
  const lum = (c) => {
    const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
  };
  const ratio = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };
  // The first opaque background from the node up (the page's own background at the top).
  const bgOf = (node) => {
    for (let n = node; n; n = n.parentElement) {
      const c = rgb(getComputedStyle(n).backgroundColor);
      if (c && c.a === 1) return c;
    }
    return rgb(getComputedStyle(document.body).backgroundColor);
  };
  const out = [];
  const fx = document.getElementById('css-fixture');
  for (const n of fx.querySelectorAll('.chips .chip, #fx-pressed, .nav-desc, #fx-help, #fx-legend, #notice, .sources .rel, .passage summary, .passage blockquote')) {
    out.push({ what: `${n.className || n.id} text`, ratio: ratio(rgb(getComputedStyle(n).color), bgOf(n)), min: 4.5 });
  }
  const input = document.getElementById('fx-input');
  const ph = getComputedStyle(input, '::placeholder');
  const phColor = rgb(ph.color);
  // An opacity below 1 on the placeholder would lower the contrast it actually renders with.
  out.push({ what: `placeholder (opacity ${ph.opacity})`, ratio: Number(ph.opacity) === 1 ? ratio(phColor, bgOf(input)) : 0, min: 4.5 });
  const border = rgb(getComputedStyle(input).borderTopColor);
  out.push({ what: 'input border vs field', ratio: ratio(border, bgOf(input)), min: 3 });
  out.push({ what: 'input border vs page', ratio: ratio(border, rgb(getComputedStyle(document.body).backgroundColor)), min: 3 });
  const btn = fx.querySelector('.examples button');
  out.push({ what: 'button border vs page', ratio: ratio(rgb(getComputedStyle(btn).borderTopColor), rgb(getComputedStyle(document.body).backgroundColor)), min: 3 });
  return out;
}

async function ask(page) {
  await page.click('.nav-list a[data-route="ask"]');
  const scr = page.locator('[data-screen="ask"]');
  await scr.locator('textarea[name=question]').fill(QUESTION);
  await scr.locator('button[type=submit]').click();
  await scr.locator('.answer, .error').first().waitFor();
  check(await scr.locator('.error').count() === 0, 'Ask failed');
}

async function show(page, route) {
  await page.click(`.nav-list a[data-route="${route}"]`);
  await page.locator(`[data-screen="${route}"] h1`).waitFor({ state: 'visible' });
  if (route === 'library') await page.locator('[data-screen="library"] .bars').first().waitFor();
  if (route === 'knowledge' || route === 'research' || route === 'about') await page.waitForLoadState('networkidle');
}

async function main() {
  if (!BASE) throw new Error('AISCI_UI_URL is not set');
  const browser = await chromium.launch();
  try {
    // ---- 1 and 6: contrast and the rules the UI modules rely on, in both schemes ----
    for (const scheme of ['light', 'dark']) {
      const page = await browser.newPage({ colorScheme: scheme });
      page.setDefaultTimeout(30000);
      await page.goto(BASE + '/#ask');
      await page.locator('[data-screen="ask"] h1').waitFor();
      await page.evaluate(buildFixture);
      for (const r of await page.evaluate(measureContrast)) {
        check(r.ratio >= r.min, `${scheme}: ${r.what} contrast ${r.ratio.toFixed(2)} < ${r.min}`);
      }
      const s = await page.evaluate(() => {
        const cs = (id, pseudo) => getComputedStyle(document.getElementById(id), pseudo);
        const root = getComputedStyle(document.documentElement);
        const tok = (name) => { const p = document.createElement('i'); p.style.color = `var(${name})`; document.body.append(p);
          const c = getComputedStyle(p).color; p.remove(); return c; };
        const chip = (cls) => getComputedStyle(document.querySelector(`#css-fixture .${cls}`));
        const sr = document.getElementById('fx-sr').getBoundingClientRect();
        const ex = cs('fx-examples');
        const src = document.getElementById('fx-src');
        src.focus();
        return {
          warn: tok('--warn'), warnSoft: tok('--warn-soft'), danger: tok('--danger'), accent: tok('--accent'),
          accentSoft: tok('--accent-soft'),
          badges: Object.fromEntries(['st-refuted', 'st-cancelling', 'st-cancelled', 'st-interrupted', 'st-error'].map((c) =>
            [c, [chip(c).color, chip(c).backgroundColor]])),
          srSize: [sr.width, sr.height], srClip: cs('fx-sr').clipPath + '|' + cs('fx-sr').clip, srPos: cs('fx-sr').position,
          stale: cs('fx-stale').opacity,
          notice: [cs('notice').paddingTop, cs('notice').display],
          fieldset: [cs('fx-fieldset').borderTopWidth, cs('fx-fieldset').paddingTop, cs('fx-fieldset').marginTop],
          legendSize: cs('fx-legend').fontSize, labelSize: getComputedStyle(document.querySelector('#css-fixture .field > span')).fontSize,
          help: [cs('fx-help').fontSize, cs('fx-help').color], text2: tok('--text-2'),
          examples: [ex.display, ex.flexWrap],
          // getComputedStyle does not resolve the ::-webkit-progress-* parts; the element carries the same tokens.
          progress: [cs('fx-progress').color, cs('fx-progress').backgroundColor, cs('fx-progress').accentColor],
          surface2: tok('--surface-2'),
          srcFocus: [cs('fx-src').outlineStyle, cs('fx-src').outlineColor, cs('fx-src').backgroundColor, cs('fx-src').outlineOffset],
          passage: cs('fx-passage').gridColumnStart,
          lx: [cs('fx-lx-fill').fill, cs('fx-lx-stroke').stroke, cs('fx-lx-retry-fill').fill],
          lxSize: [document.querySelector('#fx-empty .lx').getBoundingClientRect().width, document.getElementById('fx-lx-retry').getBoundingClientRect().width],
          empty: [cs('fx-empty').display, cs('fx-empty').columnGap],
          pressedBefore: cs('fx-pressed', '::before').content,
          corpusMinHeight: parseFloat(getComputedStyle(document.getElementById('corpus-size')).minHeight) || 0,
          corpusLineHeight: parseFloat(getComputedStyle(document.getElementById('corpus-size')).lineHeight) || 0,
        };
      });
      for (const c of ['st-refuted', 'st-cancelling', 'st-cancelled', 'st-interrupted']) {
        check(s.badges[c][0] === s.warn && s.badges[c][1] === s.warnSoft, `${scheme}: .${c} is not on the warn palette: ${s.badges[c]}`);
      }
      check(s.badges['st-error'][0] === s.danger, `${scheme}: .st-error is not danger red`);
      check(s.srSize[0] <= 1 && s.srSize[1] <= 1 && s.srPos === 'absolute' && /inset|rect\(0/.test(s.srClip), `${scheme}: .sr-only is not visually hidden: ${JSON.stringify(s)}`);
      check(s.stale === '0.55', `${scheme}: .stale opacity ${s.stale}`);
      check(s.notice[0] !== '0px', `${scheme}: #notice has no padding`);
      check(s.fieldset.every((v) => v === '0px'), `${scheme}: fieldset not reset: ${s.fieldset}`);
      check(s.legendSize === s.labelSize, `${scheme}: legend ${s.legendSize} vs field label ${s.labelSize}`);
      check(s.help[1] === s.text2, `${scheme}: .help is not muted: ${s.help}`);
      check(s.examples[0] === 'flex' && s.examples[1] === 'wrap', `${scheme}: .examples is not a wrapping row: ${s.examples}`);
      check(s.progress[0] === s.accent && s.progress[1] === s.surface2 && s.progress[2] === s.accent, `${scheme}: progress colours ${s.progress}`);
      check(s.srcFocus[0] === 'solid' && s.srcFocus[1] === s.accent && s.srcFocus[2] === s.accentSoft && s.srcFocus[3] === '-2px',
        `${scheme}: focused source has no visible outline: ${s.srcFocus}`);
      check(s.passage === '2', `${scheme}: the cited passage does not sit under the citation: grid-column-start ${s.passage}`);
      check(s.lx[0] === s.accent, `${scheme}: .lx-accent fill ${s.lx[0]} is not the accent`);
      check(s.lx[1] === s.danger, `${scheme}: .lx-danger-stroke stroke ${s.lx[1]} is not danger`);
      check(s.lx[2] === s.warn, `${scheme}: retrying .lx-accent fill ${s.lx[2]} is not warn`);
      check(s.lxSize[0] === 96 && s.lxSize[1] === 20, `${scheme}: .lx sizes ${s.lxSize}`);
      check(s.empty[0] === 'flex' && s.empty[1] === '16px', `${scheme}: .empty with an .lx host: ${s.empty}`);
      check(s.pressedBefore.includes('✓'), `${scheme}: a pressed chip has no check mark (${s.pressedBefore})`);
      check(s.corpusMinHeight >= s.corpusLineHeight && s.corpusLineHeight > 0, `${scheme}: #corpus-size reserves no line (${s.corpusMinHeight} < ${s.corpusLineHeight})`);
      await page.close();
    }

    // ---- 2: tablet width ----
    {
      const page = await browser.newPage({ viewport: { width: 768, height: 1024 } });
      page.setDefaultTimeout(30000);
      await page.goto(BASE + '/#ask');
      await ask(page);
      const w = await page.evaluate(() => document.querySelector('[data-screen="ask"] .split > div').getBoundingClientRect().width);
      check(w >= 400, `768 px: the answer column is ${Math.round(w)} px wide`);
      await page.close();
    }

    // ---- 3: phone nav, desktop side bar ----
    {
      const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
      page.setDefaultTimeout(30000);
      await page.goto(BASE + '/#ask');
      await page.locator('[data-screen="ask"] h1').waitFor();
      const tops = await page.evaluate(() => [...document.querySelectorAll('.nav-list a')].map((a) => Math.round(a.getBoundingClientRect().top)));
      check(tops.length === 6 && new Set(tops).size === 1, `390 px: nav links on more than one row (tops ${tops})`);
      const deco = await page.evaluate(() => getComputedStyle(document.getElementById('status-chip')).textDecorationLine);
      check(deco === 'none', `the status chip link is underlined (${deco})`);
      const foot = await page.evaluate(() => { const f = document.querySelector('.nav-foot'); return [getComputedStyle(f).display, f.getBoundingClientRect().width]; });
      check(foot[0] !== 'none', '390 px: the nav footer line is hidden');
      await page.evaluate(buildFixture);
      check(await page.evaluate(() => getComputedStyle(document.getElementById('fx-desc')).display) === 'none', '390 px: nav descriptions are shown');
      await page.setViewportSize({ width: 1280, height: 400 });
      check(await page.evaluate(() => getComputedStyle(document.querySelector('.side')).overflowY) === 'auto', '1280 px: the side bar does not scroll');
      check(await page.evaluate(() => getComputedStyle(document.getElementById('fx-desc')).display) !== 'none', '1280 px: nav descriptions are hidden');
      await page.close();
    }

    // ---- 4: forced colours ----
    {
      const page = await browser.newPage({ forcedColors: 'active' });
      page.setDefaultTimeout(30000);
      await page.goto(BASE + '/#library');
      await show(page, 'library');
      await page.evaluate(buildFixture);
      const f = await page.evaluate(() => ({
        bar: getComputedStyle(document.querySelector('.bars i')).backgroundColor,
        canvas: getComputedStyle(document.getElementById('fx-canvas')).backgroundColor,
        scheme: matchMedia('(forced-colors: active)').matches,
        pressed: getComputedStyle(document.getElementById('fx-pressed')).outlineStyle,
      }));
      check(f.scheme && /^rgb\(/.test(f.canvas), `forced colours not active or Canvas unresolved: ${JSON.stringify(f)}`);
      check(f.bar !== f.canvas, `forced colours: .bars i background ${f.bar} equals Canvas`);
      check(f.pressed === 'solid', `forced colours: a pressed chip has no outline (${f.pressed})`);
      await page.close();
    }

    // ---- 5: text spacing at 320 px ----
    {
      const page = await browser.newPage({ viewport: { width: 320, height: 640 } });
      page.setDefaultTimeout(30000);
      await page.goto(BASE + '/#ask');
      // Through the CSSOM: the page's CSP blocks an inline style element.
      await page.evaluate(() => {
        const sheet = document.styleSheets[0];
        sheet.insertRule('* { line-height: 1.5 !important; letter-spacing: 0.12em !important; word-spacing: 0.16em !important; }', sheet.cssRules.length);
        sheet.insertRule('p { margin-bottom: 2em !important; }', sheet.cssRules.length);
      });
      await ask(page);
      for (const route of SCREENS) {
        await show(page, route);
        const sw = await page.evaluate(() => document.documentElement.scrollWidth);
        check(sw <= 320, `320 px with text spacing: #${route} scrolls sideways (scrollWidth ${sw})`);
      }
      // Long unbroken values the fixture corpus does not have: model names, URLs, titles, the gate chip.
      await page.evaluate(() => {
        const long = 'x'.repeat(60);
        const box = document.createElement('div');
        box.innerHTML = `
          <div class="meta"><span>Verifier: <b>llm_${long}</b></span></div>
          <ol class="sources"><li><code>[S1]</code><span><a href="#">https://example.org/${long}</a></span><span class="rel muted">5.0/10</span></li></ol>
          <div class="section-head"><h3>Promoted claims</h3><span class="chip chip-warn gate">pending human review before anything is acted on</span></div>
          <article class="hit"><h3><a href="#">Title_${long}</a></h3></article>`;
        document.querySelector('main').append(box);
      });
      const sw = await page.evaluate(() => document.documentElement.scrollWidth);
      check(sw <= 320, `320 px with text spacing: long values scroll the page sideways (scrollWidth ${sw})`);
      await page.close();
    }

    // ---- 7: a Library year chart with many years stays inside the page ----
    // The fixture corpus has three years; the chart here is built by the screen's own yearChart
    // with 45 years, so each column is a few px wide and the always-visible end labels are wider
    // than their column.
    for (const width of [320, 390, 768]) {
      const page = await browser.newPage({ viewport: { width, height: 800 } });
      page.setDefaultTimeout(30000);
      await page.goto(BASE + '/#library');
      await show(page, 'library');
      await page.evaluate(async () => {
        // Resolved against the page's own module script, so the check follows the static mount.
        const app = document.querySelector('script[type="module"][src]').src;
        const { yearChart } = await import(new URL('js/library.js', app).href);
        const years = Array.from({ length: 45 }, (_, i) => ({ year: 1981 + i, count: 10 + i }));
        const chart = yearChart(years);
        const old = document.querySelector('[data-screen="library"] .years');
        if (old) old.replaceWith(chart); else document.querySelector('[data-screen="library"]').append(chart);
        // Let the chart's ResizeObserver set the label visibility.
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      });
      const r = await page.evaluate(() => ({
        sw: document.documentElement.scrollWidth,
        vw: document.documentElement.clientWidth,
        cols: document.querySelectorAll('[data-screen="library"] .years > div').length,
      }));
      check(r.cols === 45, `${width} px: the year chart has ${r.cols} columns, expected 45`);
      check(r.sw <= r.vw, `${width} px: a 45-year chart scrolls the page sideways (scrollWidth ${r.sw} > ${r.vw})`);
      await page.close();
    }
  } finally {
    await browser.close();
  }
  if (problems.length) {
    console.log(problems.join('\n'));
    process.exit(1);
  }
  console.log('ok: contrast, tablet, phone nav, forced colours, text spacing, shared rules');
}

main().catch((e) => {
  console.log([...problems, e && e.stack ? e.stack : String(e)].join('\n'));
  process.exit(2);
});
