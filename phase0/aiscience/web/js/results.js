/* The result of a research job, in reading order: the goal in full with how the run stopped and
   its settings, a summary strip for THIS run (tested, promoted, rounds, evaluations), the notice
   that says how to read the promotions (the placeholder oracle first), what the run covered in
   each selected domain (a small table), this run's promotions with the next step under them (a
   link to review them in the ledger), the ledger's running totals, the meta-review and caveats.
   A job result carries this run's `promoted` rows and `tested` count, `coverage` (one row per
   selected domain and objective), `literature` ({proposed, untestable}), `fdr` (what the
   promotion gate corrected for) and `ledger.counts` for the whole persisted ledger (earlier runs
   included). The job's parameters (opts.params, from jobs.js) supply the rounds and
   evaluations asked for.

   Also the play-once animations (animEnd, animOnce): the outcome glyphs of the ledger totals here,
   and the empty-ledger animation that ledger.js and research.js put in an empty box. Each mount
   is recorded with keepAnim (dom.js), so the view that replaces it calls dropAnims first. */
import { el, int, pval, stripDocRefs, emptyBox, chip, table, constant, statusLabel, oracleChip, isNum, animHosts, keepAnim } from './dom.js';
import { claimCell, signedEffect, oppositeChip } from './claims.js';
import { mountAnim } from './anim.js';

// ---------- play-once animations ----------
/* The last frame of each play-once animation (op - ip - 1 in its file, where the player stops when
   it has played once). tests/test_web_anim_states.py checks these against the files. */
export const END_FRAMES = { 'outcome-promoted': 23, 'outcome-unsupported': 23, 'outcome-refuted': 23, 'empty-ledger': 47 };
/* The animation standing on its last frame, with no motion. Returns the handle. */
export function animEnd(host, slug) {
  const h = mountAnim(host, slug, { autoplay: false, loop: false });
  h.goToAndStop(END_FRAMES[slug]);
  return keepAnim(host, h);
}
/* The first mount of a slug in this page session plays it once; every later mount stands on the
   last frame (animEnd). Under reduced motion nothing plays either way (mountAnim). */
const played = new Set();
export function animOnce(host, slug) {
  if (played.has(slug)) return animEnd(host, slug);
  played.add(slug);
  return keepAnim(host, mountAnim(host, slug, { loop: false }));
}

/* Budget.exhausted returns stopped_reason 'budget' for the evaluation and the time limit alike;
   `budget_kind` ('evaluations' | 'seconds') says which one stopped the run. The server never
   sends a stopped_reason 'seconds' or 'time'. 'cancelled' is a run stopped from the Stop button
   (between oracle batches; everything tested so far is in the ledger). */
const rounds = (r) => `${int(r.rounds_run)} round${r.rounds_run === 1 ? '' : 's'}`;
export const STOP_COPY = { rounds: (r) => `Stopped after ${rounds(r)}`,
  budget: (r) => (r.budget_kind === 'seconds' ? 'Time budget reached' : r.budget_kind === 'evaluations' ? 'Evaluation budget spent' : 'Budget spent'),
  cancelled: (r) => `Stopped by you after ${rounds(r)}; tested claims were saved.`,
  no_new_testable: () => 'No new testable hypotheses', oracle_failed: () => 'Stopped: the oracle failed',
  safety: () => 'Stopped by the safety screen' };
export const stopCopy = (r) => (Object.hasOwn(STOP_COPY, r.stopped_reason) ? STOP_COPY[r.stopped_reason](r) : (r.stopped_reason || '—'));
// ---------- Research ----------
/* The gate value of a run waiting for a person's approval (not a stop); jobs.js imports it. */
export const GATE_PENDING = 'pending-human-review';
/* A number strip cell: .stat > .n (the number, an optional muted ' of <budget>' and an optional
   icon host after them, so every number starts at the same x) and .l (the label). `full`, when
   given, is the label's longer wording: the tile's title, and the rest of it after the label is
   visually hidden text, so the label reads in full to assistive technology. */
const stat = (n, label, { host = null, of = null, full = null } = {}) => {
  const rest = full && full !== label ? (full.startsWith(label) ? full.slice(label.length) : ` (${full})`) : '';
  return el('div', { class: 'stat', title: rest ? full : null },
    el('div', { class: 'n' }, el('span', { class: 'v', text: n }), of != null ? el('span', { class: 'of', text: ` of ${of}` }) : null, host),
    el('div', { class: 'l' }, label, rest ? el('span', { class: 'sr-only', text: rest }) : null));
};
/* The ledger totals: the whole ledger, in pipeline order (total, designed, tested, unsupported,
   supported, refuted, promoted; 'proposed' after total, and duplicate and untestable at the end,
   each only while above zero). Each tile shows the status word alone, so no label wraps; the
   longer reading from statusLabel (dom.js, the vocabulary every screen uses: 'designed
   (awaiting test)', 'refuted (did not replicate)') completes the label as visually hidden text,
   is the tile's title and is spelled out in the help line above the tiles (COUNTS_CAPTION). 'tested' counts the entries with a p-value
   (supported, unsupported, refuted and promoted ones), so it overlaps the status cells. The
   promoted, unsupported and refuted cells with a count above zero carry a 24 px glyph inline
   after the number (one player per cell, none in table rows; the text says everything the glyph
   does), so every number starts at the same x and keeps the same baseline. Since the counts are
   whole-ledger totals, a glyph stands on its last frame with no motion; only with
   opts.celebrate (the job finished while its card was open and this run promoted a claim) does
   the promoted glyph play, once, after PROMOTED_DELAY_MS. A link to Knowledge follows. */
const COUNT_ORDER = ['total', 'proposed', 'designed', 'tested', 'unsupported', 'supported', 'refuted', 'promoted', 'duplicate', 'untestable'];
const WHEN_ABOVE_ZERO = new Set(['proposed', 'duplicate', 'untestable']);
export const COUNTS_CAPTION = 'Whole ledger, all runs in this data directory. designed = awaiting test; '
  + 'supported = awaiting replication; refuted = did not replicate; tested = entries with a p-value '
  + '(supported, unsupported, refuted and promoted ones), so it overlaps the other counts.';
export const GLYPHS = { promoted: 'outcome-promoted', unsupported: 'outcome-unsupported', refuted: 'outcome-refuted' };
export const PROMOTED_DELAY_MS = 150;
export const KNOWLEDGE_HREF = '#knowledge';
/* Where a finished run's claims are reviewed: the ledger's promoted filter when the run promoted
   something, else the whole ledger (what was tested). The ledger's filters are statuses, not
   jobs, so the promoted filter also lists earlier runs' promotions. jobs.js uses it for the card's
   'Review in ledger' link. */
export const ledgerHref = (r) => (r && Array.isArray(r.promoted) && r.promoted.length ? '#knowledge/promoted' : '#knowledge/all');
export const reviewText = (n) => `Review ${n === 1 ? 'this claim' : `these ${int(n)} claims`}`;
export const NOTHING_PROMOTED = 'Nothing was promoted this run. Unsupported means not significant on this budget; refuted means '
  + 'it failed held-out replication. Re-run with more rounds, or see what was tested in the ledger.';
const ledgerCounts = (r) => (r.ledger && r.ledger.counts) || {};
export function countsStrip(r, opts = {}) {
  const c = ledgerCounts(r);
  const keys = COUNT_ORDER.filter((k) => !WHEN_ABOVE_ZERO.has(k) || Number(c[k]) > 0);
  const glyphKeys = keys.filter((k) => Object.hasOwn(GLYPHS, k) && Number(c[k]) > 0);
  const hosts = animHosts(glyphKeys.length, 24);
  const hostOf = new Map(glyphKeys.map((k, i) => [k, hosts[i]]));
  const strip = el('div', { class: 'ledger-totals' }, el('h3', { text: 'Ledger totals' }), el('p', { class: 'help', text: COUNTS_CAPTION }),
    el('div', { class: 'stats' }, keys.map((k) => stat(int(c[k]), k, { host: hostOf.get(k) || null, full: statusLabel(k) }))),
    el('p', { class: 'help' }, el('a', { href: KNOWLEDGE_HREF, text: 'See the whole ledger in Knowledge' })));
  for (const k of glyphKeys) {
    const host = hostOf.get(k);
    if (k === 'promoted' && opts && opts.celebrate) {
      const h = keepAnim(host, mountAnim(host, GLYPHS[k], { autoplay: false, loop: false }));
      setTimeout(() => h.play(), PROMOTED_DELAY_MS);   // a no-op once the strip has been dropped
    } else {
      animEnd(host, GLYPHS[k]);
    }
  }
  return strip;
}
/* The summary strip of THIS run: tested, promoted, rounds run (of the rounds asked for) and
   oracle evaluations (of the budget), from the result and the job's parameters. */
export function runSummary(r, params = null) {
  const p = params && typeof params === 'object' ? params : {};
  const promoted = Array.isArray(r.promoted) ? r.promoted.length : 0;
  return el('div', { class: 'stats run-summary', role: 'group', 'aria-label': 'This run' },
    stat(int(r.tested), 'tested this run'),
    stat(int(promoted), 'promoted this run'),
    stat(int(r.rounds_run), 'rounds run', { of: isNum(p.rounds) ? int(p.rounds) : null }),
    stat(int(r.evaluations), 'oracle evaluations', { of: isNum(p.budget_evaluations) ? int(p.budget_evaluations) : null }));
}
/* The sentence under the promoted table that says what the gate did, from the result's `fdr`
   ({method, q, family_size, holdout_alpha}; HypothesisLedger.fdr_info). Null without one. The
   held-out test passes at p <= alpha (program._falsify). */
export function fdrCaption(fdr) {
  if (!fdr || typeof fdr !== 'object') return null;
  const q = isNum(fdr.q) ? String(fdr.q) : 'the run’s q';
  const n = isNum(fdr.family_size) ? int(fdr.family_size) : 'the';
  const alpha = isNum(fdr.holdout_alpha) ? ` and the held-out p is at most ${fdr.holdout_alpha}` : ' and the claim replicates on held-out seeds';
  return 'p is from a one-sided Welch t-test, unadjusted. '
    + `Promoted when the unadjusted p passes ${fdr.method || 'Benjamini-Hochberg'} at q = ${q} over all ${n} tests in this data directory${alpha}. `
    + 'The largest promoted p can be as high as q.';
}
const oracleKey = (p) => (p.oracle && typeof p.oracle === 'object' ? `${p.oracle.kind}\u0000${p.oracle.name}` : '');
const isPlaceholder = (p) => Boolean(p && p.oracle && p.oracle.kind === 'placeholder');
/* The promoted rows as a table built with { stack: true }. When its box is narrower than the table
   needs (styles.css: a container query on .promoted-block, and the global rule at 760 px and
   below) each row is a block: the claim, then p, held-out p and the effect on one row of three
   (the 'stat-cell' columns), then the oracle, domain and round on one small line (the
   'meta-cell' columns), so nothing hides behind a sideways scroll.
   `opts.multiDomain`: the run selected more than one domain, so the domain column shows even when
   every promoted row is from one of them; without it the column shows when the rows differ.
   When every row has the same oracle, the oracle column is left out and a caption under the
   table names it once (the placeholder oracle as its warn chip). */
export function promotedTable(rows, opts = {}) {
  if (!rows.length) return emptyBox(NOTHING_PROMOTED);
  const withOracle = rows.some((p) => p.oracle);
  const sameOracle = withOracle && rows.every((p) => oracleKey(p) === oracleKey(rows[0]));
  const showOracle = withOracle && !sameOracle;
  const showDomain = typeof opts.multiDomain === 'boolean' ? opts.multiDomain : !constant(rows, 'domain');
  const cols = [
    { label: 'Claim', cls: 'wide', render: (p) => claimCell(p.statement, p.claim) },
    { label: 'p', num: true, cls: 'stat-cell', render: (p) => pval(p.p) },
    { label: 'Held-out p', num: true, cls: 'stat-cell', render: (p) => pval(p.holdout_p) },
    { label: 'Effect (Δ score, 0-1)', num: true, cls: 'stat-cell c-effect', render: (p) => el('span', {}, signedEffect(p.effect), oppositeChip(p) ? ' ' : null, oppositeChip(p)) },
    showOracle && { label: 'Oracle', cls: 'meta-cell c-oracle', render: (p) => oracleChip(p.oracle) || '—' },
    showDomain && { label: 'Domain', cls: 'meta-cell', render: (p) => p.domain || '—' },
    { label: 'Run round', num: true, cls: 'meta-cell c-round', render: roundCell },
  ].filter(Boolean);
  const tbl = table(cols, rows.map((p) => ({ data: p })), 'Promoted this run', { stack: true });
  tbl.classList.add('promoted-table');
  const chipOf = sameOracle ? oracleChip(rows[0].oracle) : null;
  if (!chipOf) return tbl;
  return el('div', { class: 'stack-tight' }, tbl,
    el('p', { class: 'help oracle-caption' }, `Every row was scored by the same oracle: `, chipOf));
}
/* The round of this run a promoted claim was proposed in, counted from 1 like 'Stopped after 3
   rounds' (the server's run_round); 'earlier run' for a claim proposed in an earlier run and
   replicated in this one. A result from an older server, without run_round, shows the ledger's
   round tag. */
function roundCell(p) {
  if (Object.hasOwn(p, 'run_round')) return p.run_round == null ? el('span', { class: 'muted', text: 'earlier run' }) : int(p.run_round);
  return int(p.round);
}
/* One coverage row as a line, worded like surface.coverage_text (the CLI prints the same; the
   counts are plain numbers, not locale-formatted, so the two agree):
   'chemistry / quality: 8 tested, 6 promoted', 'biology / helix: 0 tested, 8 designed, not tested yet (a later run tests them)'.
   The screen shows the same counts as a table (coverageBlock); this is its text form. */
export function coverageText(row) {
  const head = row.objective ? `${row.domain ?? ''} / ${row.objective}` : String(row.domain ?? '');
  const parts = [`${row.tested ?? 0} tested`];
  if (row.promoted) parts.push(`${row.promoted} promoted`);
  if (row.waiting) parts.push(`${row.waiting} designed, not tested yet (a later run tests them)`);
  return `${head}: ${parts.join(', ')}`;
}
const coverageRows = (r) => (Array.isArray(r.coverage) ? r.coverage.filter((c) => c && typeof c === 'object') : []);
/* The run selected more than one domain (decided from coverage, which has a row per selected
   domain; null when the result has no coverage). */
function multiDomain(r) {
  const rows = coverageRows(r);
  return rows.length ? new Set(rows.map((c) => c.domain)).size > 1 : null;
}
export const COVERAGE_CAPTION = 'Still designed: proposed and pre-registered but not tested yet; a later run tests them.';
/* What the run covered in each selected domain: a table (domain with its objective, tested,
   promoted, still designed), the 'a later run tests them' remark once under it, and the
   untestable-literature line. */
function coverageBlock(r) {
  const rows = coverageRows(r);
  const lit = r.literature && typeof r.literature === 'object' ? r.literature : null;
  const untestable = lit && isNum(lit.untestable) ? lit.untestable : 0;
  if (!rows.length && !untestable) return null;
  const n = (x) => (isNum(x) ? int(x) : '0');
  return el('div', { class: 'coverage' }, el('h3', { text: 'By domain' }),
    rows.length ? table([
      { label: 'Domain', render: (c) => el('span', { class: 'cov-domain' }, String(c.domain ?? ''), c.objective ? el('span', { class: 'tag', text: String(c.objective) }) : null) },
      { label: 'Tested', num: true, render: (c) => n(c.tested) },
      { label: 'Promoted', num: true, render: (c) => n(c.promoted) },
      { label: 'Still designed', num: true, render: (c) => n(c.waiting) },
    ], rows.map((c) => ({ data: c })), 'This run by domain') : null,
    rows.some((c) => Number(c.waiting) > 0) ? el('p', { class: 'help', text: COVERAGE_CAPTION }) : null,
    untestable > 0 ? el('p', { class: 'help', text: `${int(untestable)} literature proposal${untestable === 1 ? '' : 's'} could not be turned into an oracle test and stay${untestable === 1 ? 's' : ''} untestable.` }) : null);
}
/* The meta-review: the lessons text's first line (the summary) plus the statement lists the API
   sends structurally in `lessons_items`; statements are list items as they are, never split. Lines
   of the text that repeat those lists are left out; any other line (e.g. an LLM meta-reviewer's
   text) is shown as a paragraph. Without `lessons_items` every line is a paragraph. */
// Labels match the reader headings HypothesisLedger.lessons() writes, so the
// structured lists replace those lines instead of repeating them.
const LESSON_LISTS = [['supported', 'Promoted or supported so far'],
  ['provisional', 'Promoted earlier, no longer BH-significant over the current stream (provisional)'],
  ['refuted', 'Refuted: failed held-out replication (the effect did not reproduce)'],
  ['unsupported', 'Unsupported: not significant yet (may be retested with more replicates)']];
export function lessonsBlock(text, items) {
  const lines = String(text || '').split(/\n+/).filter((l) => l.trim());
  const structured = items && typeof items === 'object';
  const listed = (line) => structured && LESSON_LISTS.some(([, label]) => line.startsWith(label + ':'));
  const paras = lines.filter((l, i) => i === 0 || !listed(l)).map((l) => el('p', { text: l }));
  const lists = structured ? LESSON_LISTS.filter(([k]) => Array.isArray(items[k]) && items[k].length)
    .map(([k, label]) => el('div', {}, el('b', { text: label }), el('ul', { class: 'claims' }, items[k].map((it) => el('li', {}, claimCell(it)))))) : [];
  const nodes = [...paras.slice(0, 1), ...lists, ...paras.slice(1)];
  return nodes.length > 1
    ? el('div', { class: 'stack' }, nodes[0], el('details', {}, el('summary', { text: 'Show the full meta-review' }), ...nodes.slice(1)))
    : el('div', {}, nodes);
}
/* What a gate id means for the person reading the result; an unknown id prints as itself. */
export const GATE_TEXT = {
  'route-to-human-biosecurity-review': 'This goal needs a human biosecurity review before it can run.',
};
/* A safety stop, or any gate other than pending human review: no experiments are summarised. */
function stoppedAtGate(r, caveats) {
  const gate = r.gate || 'unknown';
  const why = Object.hasOwn(GATE_TEXT, gate) ? GATE_TEXT[gate] : 'The run is held at this gate.';
  const head = r.stopped_reason === 'safety' ? 'Stopped by the safety screen. Nothing was tested.' : `${stopCopy(r)}.`;
  return el('div', { class: 'stack' },
    el('div', { class: 'error', role: 'alert' }, el('b', { text: head }), ' ', `${why} (gate: ${gate})`),
    caveats.length ? el('ul', { class: 'help caveats' }, caveats.map((c) => el('li', { text: c }))) : null);
}
const plural = (n, one, many) => `${int(n)} ${n === 1 ? one : many}`;
export const PLACEHOLDER_NOTE = 'They demonstrate the pipeline and are not evidence about these candidates.';
export const PLACEHOLDER_ENV = ['Set ', 'AISCI_SIM=rdkit', ' for computed chemistry scores.'];
export const NOT_A_DISCOVERY = 'None is a discovery until a human reviews it.';
/* The notice above the run's numbers. When any promoted row was scored by the placeholder oracle
   (pseudo-random scores from a hash), it is a warn notice whose bold lead says so, with the
   environment variable on a help line of its own. Otherwise it is a neutral notice: how many
   claims passed the gate this run and that none is a discovery until a human reviews it. */
function resultBand(promoted, total) {
  const n = promoted.length;
  const ph = promoted.filter(isPlaceholder).length;
  const so = total != null ? ` (${int(total)} promoted in the ledger so far)` : '';
  if (n === 0) {
    return el('div', { class: 'band' }, el('b', { text: 'No claim passed the statistical gate in this run.' }),
      Number(total) > 0 ? ` ${int(total)} promoted in the ledger so far.` : '');
  }
  if (!ph) {
    return el('div', { class: 'band' }, el('b', { text: `${plural(n, 'new claim', 'new claims')} passed the statistical gate this run` }), so,
      `. ${NOT_A_DISCOVERY}`);
  }
  const others = n - ph;
  return el('div', { class: 'band warn placeholder', role: 'note' },
    el('b', { text: `${plural(ph, 'claim', 'claims')} passed the statistical gate on a PLACEHOLDER oracle (random scores).` }),
    ` ${PLACEHOLDER_NOTE}`,
    others > 0 ? ` ${plural(others, 'other new claim', 'other new claims')} passed on another oracle.` : '',
    total != null ? ` ${int(total)} promoted in the ledger so far.` : '', ` ${NOT_A_DISCOVERY}`,
    el('p', { class: 'help env-hint' }, PLACEHOLDER_ENV[0], el('code', { text: PLACEHOLDER_ENV[1] }), PLACEHOLDER_ENV[2]));
}
/* The goal in full at body size, under a label that says what it is used for, then a line with
   how the run stopped and its settings (q, domains, literature) when the parameters are known. */
function goalBlock(r, params) {
  const p = params && typeof params === 'object' ? params : {};
  const bits = [stopCopy(r)];
  if (isNum(p.q)) bits.push(`q ${p.q}`);
  if ('domains' in p) bits.push(Array.isArray(p.domains) && p.domains.length ? p.domains.join(', ') : 'all domains');
  if (p.literature) bits.push('literature');
  return el('div', { class: 'result-goal' },
    el('p', { class: 'help', text: 'Goal (used for the safety screen and for literature proposals): ' }),
    el('p', { class: 'goal-text', text: r.goal || '' }),
    el('p', { class: 'help run-meta', text: bits.join(' · ') }));
}
/* opts.fresh: the job finished while its card was open, so a run that promoted a claim plays the
   promoted glyph once (countsStrip). opts.params: the job's parameters. */
export function researchResult(r, opts = {}) {
  const promoted = Array.isArray(r.promoted) ? r.promoted : [];
  const caveats = (Array.isArray(r.caveats) ? r.caveats : []).map(stripDocRefs);
  if (r.stopped_reason === 'safety' || (r.gate && r.gate !== GATE_PENDING)) return stoppedAtGate(r, caveats);
  const params = opts && opts.params;
  const multi = multiDomain(r);
  const caption = fdrCaption(r.fdr);
  return el('div', { class: 'stack research-result' },
    goalBlock(r, params),
    runSummary(r, params),
    resultBand(promoted, ledgerCounts(r).promoted),
    coverageBlock(r),
    el('div', { class: 'promoted-block' },
      // Non-pending gates returned above; a missing gate (older server) is treated as pending.
      el('div', { class: 'section-head' }, el('h3', { text: 'Promoted this run' }), promoted.length ? chip('pending human review', 'chip-warn gate') : null),
      el('p', { class: 'help', text: 'Promoted = significant under Benjamini-Hochberg across the whole hypothesis stream and reproduced on held-out seeds, in silico. A claim stays pending until a human reviews it; nothing here is a confirmed discovery.' }),
      promotedTable(promoted, multi == null ? {} : { multiDomain: multi }),
      promoted.length && caption ? el('p', { class: 'help fdr-caption', text: caption }) : null,
      // The next step: the same place the card's 'Review in ledger' link goes.
      el('p', { class: 'next-step' }, el('a', { class: 'btn', href: ledgerHref(r),
        text: promoted.length ? reviewText(promoted.length) : 'See what was tested' }))),
    countsStrip(r, { celebrate: Boolean(opts && opts.fresh) && promoted.length > 0 }),
    r.lessons && el('div', {}, el('h3', { text: 'Meta-review' }), lessonsBlock(r.lessons, r.lessons_items)),
    caveats.length ? el('div', {}, el('h3', { text: 'Caveats' }), el('ul', { class: 'help caveats' }, caveats.map((c) => el('li', { text: c })))) : null);
}
