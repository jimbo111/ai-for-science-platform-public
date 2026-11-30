/* The result of a research job: this run's promotions, what the run covered in each selected
   domain, the ledger's running totals, the meta-review and caveats. A job result carries this
   run's `promoted` rows and `tested` count, `coverage` (one row per selected domain and
   objective), `literature` ({proposed, untestable}), `fdr` (what the promotion gate corrected
   for) and `ledger.counts` for the whole persisted ledger (earlier runs included).

   Also the play-once animations (animEnd, animOnce): the outcome glyphs of the counts strip here,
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
/* The counts strip: the whole ledger. Labels come from statusLabel (dom.js), the vocabulary every
   screen uses ('designed (awaiting test)', 'refuted (did not replicate)'). 'tested' counts the
   entries with a p-value (supported, unsupported, refuted and promoted ones), so it overlaps the
   status cells; 'proposed' is shown only when some entry is still in that transient status.
   The promoted, unsupported and refuted tiles carry a 24 px glyph above the number (one player
   per tile, none in table rows; the text says everything the glyph does); every other tile has
   an empty 24 px host, so the numbers of all tiles sit on one line. Since the counts are
   whole-ledger totals, a tile with a count above zero shows its glyph on the last frame with no
   motion, and a zero count keeps an empty box. Only with opts.celebrate (the job finished while
   its card was open and this run promoted a claim) does the promoted glyph play, once, after
   PROMOTED_DELAY_MS. */
const COUNT_ORDER = ['total', 'proposed', 'duplicate', 'untestable', 'designed', 'tested', 'supported', 'unsupported', 'refuted', 'promoted'];
export const COUNTS_CAPTION = 'Whole ledger, all runs in this data directory. tested = entries with a p-value '
  + '(supported, unsupported, refuted and promoted ones), so it overlaps the other counts.';
export const GLYPHS = { promoted: 'outcome-promoted', unsupported: 'outcome-unsupported', refuted: 'outcome-refuted' };
export const PROMOTED_DELAY_MS = 150;
const ledgerCounts = (r) => (r.ledger && r.ledger.counts) || {};
export function countsStrip(r, opts = {}) {
  const c = ledgerCounts(r);
  const keys = COUNT_ORDER.filter((k) => k !== 'proposed' || Number(c.proposed) > 0);
  const glyphKeys = keys.filter((k) => Object.hasOwn(GLYPHS, k));
  const hosts = animHosts(keys.length, 24);
  const hostOf = new Map(keys.map((k, i) => [k, hosts[i]]));
  const strip = el('div', {}, el('h3', { text: 'Ledger totals' }), el('p', { class: 'muted', text: COUNTS_CAPTION }),
    el('div', { class: 'counts' }, keys.map((k) => el('div', {}, hostOf.get(k) || null,
      el('div', { class: 'n', text: int(c[k]) }), el('div', { class: 'l', text: statusLabel(k) })))));
  for (const k of glyphKeys) {
    if (!(Number(c[k]) > 0)) continue;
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
/* `opts.multiDomain`: the run selected more than one domain, so the domain column shows even when
   every promoted row is from one of them; without it the column shows when the rows differ.
   The oracle column is left out when every row has the same oracle and it is not the placeholder. */
export function promotedTable(rows, opts = {}) {
  if (!rows.length) return emptyBox('Nothing was promoted. Unsupported means not significant on this budget; refuted means it failed held-out replication.');
  const withOracle = rows.some((p) => p.oracle);
  const showOracle = withOracle && (rows.some(isPlaceholder) || !rows.every((p) => oracleKey(p) === oracleKey(rows[0])));
  const showDomain = typeof opts.multiDomain === 'boolean' ? opts.multiDomain : !constant(rows, 'domain');
  const cols = [
    { label: 'Claim', cls: 'wide', render: (p) => claimCell(p.statement, p.claim) },
    { label: 'p', num: true, render: (p) => pval(p.p) },
    { label: 'held-out p', num: true, render: (p) => pval(p.holdout_p) },
    { label: 'effect (Δ score, 0-1)', num: true, render: (p) => el('span', {}, signedEffect(p.effect), oppositeChip(p) ? ' ' : null, oppositeChip(p)) },
    showOracle && { label: 'oracle', render: (p) => oracleChip(p.oracle) || '—' },
    showDomain && { label: 'domain', render: (p) => p.domain || '—' },
    { label: 'round', num: true, render: roundCell },
  ].filter(Boolean);
  return table(cols, rows.map((p) => ({ data: p })));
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
   'chemistry / quality: 8 tested, 6 promoted', 'biology / helix: 0 tested, 8 designed, not tested yet (a later run tests them)'. */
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
function coverageBlock(r) {
  const rows = coverageRows(r);
  const lit = r.literature && typeof r.literature === 'object' ? r.literature : null;
  const untestable = lit && isNum(lit.untestable) ? lit.untestable : 0;
  if (!rows.length && !untestable) return null;
  return el('div', { class: 'coverage' },
    rows.length ? el('ul', {}, rows.map((c) => el('li', { text: coverageText(c) }))) : null,
    untestable > 0 ? el('p', { class: 'muted', text: `${int(untestable)} literature proposal${untestable === 1 ? '' : 's'} could not be turned into an oracle test and stay${untestable === 1 ? 's' : ''} untestable.` }) : null);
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
    caveats.length ? el('ul', {}, caveats.map((c) => el('li', { text: c }))) : null);
}
const plural = (n, one, many) => `${int(n)} ${n === 1 ? one : many}`;
export const PLACEHOLDER_NOTE = 'They demonstrate the pipeline and are not evidence about these candidates. Set AISCI_SIM=rdkit for computed chemistry scores.';
/* The band above the promoted table. When any promoted row was scored by the placeholder oracle
   (pseudo-random scores from a hash), the band says so first. */
function resultBand(promoted, total) {
  const n = promoted.length;
  const ph = promoted.filter(isPlaceholder).length;
  const so = total != null ? ` (${int(total)} promoted in the ledger so far)` : '';
  if (n === 0) {
    return el('div', { class: 'band warn' }, 'No claim passed the statistical gate in this run.',
      Number(total) > 0 ? ` ${int(total)} promoted in the ledger so far.` : '');
  }
  if (!ph) {
    return el('div', { class: 'band warn' }, `${plural(n, 'new claim', 'new claims')} passed the statistical gate this run`, so,
      '. None is a discovery until a human reviews it.');
  }
  const others = n - ph;
  return el('div', { class: 'band warn placeholder', role: 'note' },
    `${plural(ph, 'claim', 'claims')} passed the statistical gate on a PLACEHOLDER oracle (random scores). ${PLACEHOLDER_NOTE}`,
    others > 0 ? ` ${plural(others, 'other new claim', 'other new claims')} passed on another oracle.` : '',
    total != null ? ` ${int(total)} promoted in the ledger so far.` : '', ' None is a discovery until a human reviews it.');
}
/* opts.fresh: the job finished while its card was open, so a run that promoted a claim plays the
   promoted glyph once (countsStrip). */
export function researchResult(r, opts = {}) {
  const promoted = Array.isArray(r.promoted) ? r.promoted : [];
  const caveats = (Array.isArray(r.caveats) ? r.caveats : []).map(stripDocRefs);
  if (r.stopped_reason === 'safety' || (r.gate && r.gate !== GATE_PENDING)) return stoppedAtGate(r, caveats);
  const multi = multiDomain(r);
  const caption = fdrCaption(r.fdr);
  return el('div', { class: 'stack' },
    resultBand(promoted, ledgerCounts(r).promoted),
    el('div', { class: 'meta' }, el('span', {}, 'Goal (used for the safety screen and for literature proposals): ', el('b', { text: r.goal || '' })),
      el('span', { text: stopCopy(r) }),
      el('span', {}, int(r.tested), ' tested this run'), el('span', {}, int(r.evaluations), ' oracle evaluations')),
    coverageBlock(r),
    el('div', {},
      // Non-pending gates returned above; a missing gate (older server) is treated as pending.
      el('div', { class: 'section-head' }, el('h3', { text: 'Promoted this run' }), promoted.length ? chip('pending human review', 'chip-warn gate') : null),
      el('p', { class: 'muted', text: 'Promoted = significant under Benjamini-Hochberg across the whole hypothesis stream and reproduced on held-out seeds, in silico. A claim stays pending until a human reviews it; nothing here is a confirmed discovery.' }),
      promotedTable(promoted, multi == null ? {} : { multiDomain: multi }),
      promoted.length && caption ? el('p', { class: 'muted fdr-caption', text: caption }) : null),
    countsStrip(r, { celebrate: Boolean(opts && opts.fresh) && promoted.length > 0 }),
    r.lessons && el('div', {}, el('h3', { text: 'Meta-review' }), lessonsBlock(r.lessons, r.lessons_items)),
    caveats.length ? el('div', {}, el('h3', { text: 'Caveats' }), el('ul', {}, caveats.map((c) => el('li', { text: c })))) : null);
}
