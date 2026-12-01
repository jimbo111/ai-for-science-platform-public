/* The hypothesis ledger on the Knowledge screen: ledgerView(ledger, opts) renders the /ledger body.

   - One intro sentence, then the status filter buttons: 'all', one per status present in
     pipeline order (LEDGER_STATUSES, then any other status the entries carry), and, set apart,
     'awaiting review' (promoted entries with no recorded review; while there are any it carries
     data-pending, which styles.css marks with a small warn dot before the label). Each button reads '<label> <count>' (the count in span.count) and is described
     (aria-describedby) by its definition in visually hidden text. The 'N of M shown' line sits
     at the end of that row. The default filter is 'promoted' when the ledger has promoted
     entries, otherwise 'all'.
   - The filter lives in the hash as '#knowledge/<filter>' (<filter> is 'all', a status, 'awaiting'
     or 'entry/<id>'). ledgerView reads it from opts.filter when given, else from location.hash when
     that is a '#knowledge/...' hash (an unknown filter there falls back to the default, rewrites
     the hash and says so in a notice); choosing a filter rewrites the hash with history.replaceState,
     only while the hash is a '#knowledge' one, so no hashchange fires. opts may instead be the
     Knowledge screen's route argument as a string (knowledge.js passes it): the live
     '#knowledge/...' hash still wins, since it holds the filter last chosen here and a refresh
     must keep it, and the string is the filter when the hash names none.
   - A text filter that matches what a row shows: the statement, the names and candidates the
     claim cell shows (claims.js claimNames), the objective, the domain and the id. A domain
     select (when there is more than one domain) and a sort select (ledger order, p, held-out p,
     effect, ledger round, either direction). The p, held-out p and effect headers sort too
     (full-cell buttons named 'Sort by ...', aria-sort on the sorted one, the arrow from
     aria-sort in styles.css); entries without a value sort last either way. 'ledger round' is
     the round counter over all runs in the data directory, from 0. A filter that matches
     nothing says what it was ('No promoted entries match "aspirin" in chemistry.') with a
     'Clear filters' button that resets the text, the domain and the status and returns focus
     to the text field.
   - One closed disclosure, 'What the columns and statuses mean': each status, the sources, the
     ledger round, the numbers and REVIEW_NOTE (a review records a human decision and does not
     change the statistics), printed once, and with promoted entries what 'promoted + rejected'
     means (PROMOTED_REJECTED).
   - Columns: status (the status word only; the longer reading is visually hidden text), claim
     (claims.js claimCell; a free-text claim is clamped to three lines with its first
     supporting paper as a link under it, the full text in Details), a Details toggle, p,
     held-out p, effect, domain with the oracle label under it (oracleChip; the column is left out
     when the domain is the same on every row and the oracle says nothing per row: one oracle
     for every row that is not the placeholder one), and review on pages with promoted rows. A
     missing number is an empty cell with the visually hidden text 'not tested'. When the ledger
     box is narrower than the table needs (styles.css, a container query), each entry becomes a
     block: status and claim, then the numbers and domain as separate items of a wrapping row,
     then the review controls and Details (on one row when the box is 600 px or wider).
   - 50 rows at a time, then 'Show 50 more (N remaining)'.
   - The 'Details' toggle (aria-expanded, 'Hide details' while open; named after the claim)
     opens a full-width row below the entry: id, total samples (e.n, the total over all arms and
     controls, not a per-arm figure), the pre-registered design hash, when it was created, the
     source and the ledger round; the parent entry (a link that filters to it), the notes, the
     supporting papers (http(s) URLs, arXiv ids and DOIs as links through safeHref, anything else
     as plain text), the oracle (its label pill and full label) and the review note.
   - The effect is signed (claims.js signedEffect) and carries the 'opposite direction observed'
     chip (oppositeChip) when the arm scored lower than the control with p above 0.95.
   - Promoted rows get reviewControls from reviews.js, joined by entry id with GET /reviews
     (fetched here unless opts.reviews, a GET /reviews body, is given). The review form opens in
     a full-width row under the entry.
   - A promoted entry whose bh_significant is false (the later, larger stream no longer BH-rejects
     it; reasoning/ledger.py summary() counts it as 'promoted_not_significant') carries the note
     LAPSED_NOTE next to its status badge and in its Details row. true or null shows no note.
   - An empty ledger shows only the intro and an empty box that links to #research, beside the
     empty-ledger animation (results.js animOnce: it plays once per page session, then stands on
     its last frame); no filters. (The Knowledge screen shows its own single empty state instead
     while the graph is empty too: knowledge.js.) */
import { el, int, pval, isNum, toMs, safeHref, extLink, emptyBox, errorBox, oracleChip, constant, dropAnims, showNotice,
  statusLabel, ARXIV_ID } from './dom.js';
import { claimCell, claimNames, signedEffect, oppositeChip } from './claims.js';
import { reviewControls, fetchReviews, REVIEW_NOTE } from './reviews.js';
import { animOnce } from './results.js';

// ---------- Knowledge: hypothesis ledger ----------
/* Every status, in pipeline order (the order of the filter buttons). */
export const LEDGER_STATUSES = ['proposed', 'designed', 'unsupported', 'supported', 'promoted', 'refuted', 'untestable', 'duplicate'];
export const PAGE = 50;
/* What each filter selects (the legend, and each filter button's description). */
export const STATUS_DEFS = {
  all: 'every entry in the ledger',
  proposed: 'proposed, not designed yet',
  designed: 'pre-registered, untested',
  unsupported: 'not significant yet',
  supported: 'passed its first test, awaiting held-out replication',
  promoted: 'BH-significant and replicated (in silico)',
  refuted: 'did not replicate',
  untestable: 'no experiment designer accepted the claim',
  duplicate: 'the same claim as an earlier entry',
  awaiting: 'promoted entries with no recorded review',
};
export const OP_LEGEND = 'domain = proposed by the domain generator; evolve / refine = derived from an earlier claim; '
  + 'generate = proposed from the papers.';
export const ROUND_DEF = 'round counter over all runs in this data directory, starting at 0.';
const NUMBER_DEFS = [
  ['p', 'the p-value of the first test (one-sided: the arm scores higher than the control).'],
  ['held-out p', 'the p-value of the pre-registered replication on held-out data.'],
  ['effect', 'difference of mean scores, arm minus control, on the objective\'s 0 to 1 score.'],
];
const INTRO = 'Every hypothesis the research program has proposed, with its test results; a promoted claim passed the '
  + 'in-silico statistical gate and waits for a person to approve or reject it.';
export const LAPSED_NOTE = 'no longer BH-significant over the whole stream';
export const PROMOTED_REJECTED = ['promoted + rejected', 'passed the statistical gate, then a person rejected it.'];
const lapsed = (e) => e.status === 'promoted' && e.bh_significant === false;
const SORTABLE = { p: 'p-value', holdout_p: 'held-out p-value', effect: 'effect' };
const SORT_OPTIONS = [['', 'Ledger order'], ['p:ascending', 'p, smallest first'], ['p:descending', 'p, largest first'],
  ['holdout_p:ascending', 'Held-out p, smallest first'], ['holdout_p:descending', 'Held-out p, largest first'],
  ['effect:descending', 'Effect, largest first'], ['effect:ascending', 'Effect, smallest first'],
  ['round:ascending', 'Ledger round, oldest first'], ['round:descending', 'Ledger round, newest first']];

/* A filter from a route argument: {status} for 'all', a status or 'awaiting'; {entry: id} for
   'entry/<id>'; null for anything else (including ''). */
export function parseLedgerFilter(arg) {
  const s = typeof arg === 'string' ? arg.trim() : '';
  if (s.startsWith('entry/') && s.length > 6) return { entry: s.slice(6) };
  if (s === 'all' || s === 'awaiting' || LEDGER_STATUSES.includes(s)) return { status: s };
  return null;
}
/* The route argument of a filter (the inverse of parseLedgerFilter). */
export const ledgerFilterArg = (f) => (f.entry != null ? `entry/${f.entry}` : f.status);

function hashArg() {
  const raw = (typeof location !== 'undefined' ? location.hash : '').replace(/^#\/?/, '');
  if (!raw.startsWith('knowledge/')) return null;
  const rest = raw.slice('knowledge/'.length);
  try { return decodeURIComponent(rest); } catch { return rest; }
}
function writeHash(f) {
  try {
    if (!/^#\/?knowledge(\/|$)/.test(location.hash)) return;     // the ledger is not what the hash shows
    const next = '#knowledge/' + encodeURIComponent(ledgerFilterArg(f)).replace(/%2F/g, '/');
    if (location.hash !== next) history.replaceState(history.state, '', next);
  } catch { /* no history API: the filter still applies, the hash just does not follow */ }
}

// Stricter than hypothesize.js's DOI (4-9 digit registrant only); the two are not interchangeable.
const DOI = /^10\.\d{4,9}\/\S+$/;
/* The link for a supporting-paper key: an http(s) URL as it is, an arXiv id (optionally 'arXiv:')
   to arxiv.org/abs, a DOI (optionally 'doi:' or a doi.org URL) to doi.org; '' for anything else. */
export function supportHref(key) {
  const s = String(key == null ? '' : key).trim();
  const url = safeHref(s);
  if (url) return url;
  const ax = s.replace(/^arxiv:/i, '');
  if (ARXIV_ID.test(ax)) return safeHref('https://arxiv.org/abs/' + ax);
  const doi = s.replace(/^doi:\s*/i, '');
  if (DOI.test(doi)) return safeHref('https://doi.org/' + doi.split('/').map(encodeURIComponent).join('/'));
  return '';
}
const paperLink = (k) => { const href = supportHref(k); return href ? extLink(href, String(k)) : el('span', { text: String(k) }); };

/* Local date and time 'YYYY-MM-DD hh:mm' ('—' when t is not a time). */
export function createdText(t) {
  const ms = toMs(t);
  if (ms == null || !isFinite(ms)) return '—';
  const d = new Date(ms);
  if (isNaN(d.getTime())) return '—';
  const two = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`;
}

/* A row's status badge: the status word ('refuted'), with the longer reading from dom.js
   statusLabel ('refuted (did not replicate)') after it as visually hidden text. */
export function statusBadge(status) {
  const s = String(status);
  const full = statusLabel(s);
  const rest = full.startsWith(s) ? full.slice(s.length) : (full === s ? '' : ` (${full})`);
  return el('span', { class: `chip st-${s}` }, s, rest ? el('span', { class: 'sr-only', text: rest }) : null);
}
/* The lowercased text a row is filtered on: what its cells show, and its id. */
export function haystack(e) {
  const c = e && e.claim && typeof e.claim === 'object' ? e.claim : null;
  return [e.statement, ...claimNames(c), c && c.objective, e.domain, e.id].filter((x) => x != null && x !== '')
    .map(String).join('\n').toLowerCase();
}

const oracleKey = (e) => (e.oracle && typeof e.oracle === 'object' ? `${e.oracle.kind || ''}|${e.oracle.name || ''}` : '');
const domId = (id) => 'ledger-detail-' + String(id).replace(/[^A-Za-z0-9_-]/g, '-');
const structured = (e) => Boolean(e.claim && typeof e.claim === 'object' && Array.isArray(e.claim.arms) && e.claim.arms.length
  && Array.isArray(e.claim.controls) && e.claim.controls.length);
const notTested = () => el('span', { class: 'sr-only', text: 'not tested' });
/* The oracle in the Details panel: its label pill (oracleChip), then its full label as plain text
   when that says more than the pill. */
function oracleDetail(o) {
  const pill = oracleChip(o);
  const full = o.label ? String(o.label).trim() : '';
  return full && full !== pill.textContent ? [pill, ' ', el('span', { class: 'oracle-full', text: full })] : [pill];
}

export function ledgerView(ledger, opts) {
  if (typeof opts === 'string') { const h = hashArg(); opts = { filter: h != null ? h : opts }; }
  opts = opts && typeof opts === 'object' ? opts : {};
  const entries = Array.isArray(ledger && ledger.entries) ? ledger.entries : [];
  const counts = (ledger && ledger.counts) || {};
  const countOf = (s) => (counts[s] != null ? counts[s] : entries.filter((e) => e.status === s).length);
  const promoted = entries.filter((e) => e.status === 'promoted');
  const hay = new Map(entries.map((e) => [e, haystack(e)]));
  const statuses = [...LEDGER_STATUSES, ...new Set(entries.map((e) => e.status)
    .filter((s) => typeof s === 'string' && s && !LEDGER_STATUSES.includes(s)))];

  // ---- state
  const fallback = () => ({ status: countOf('promoted') > 0 ? 'promoted' : 'all' });
  const given = Object.hasOwn(opts, 'filter') ? opts.filter : hashArg();
  let filter = parseLedgerFilter(given) || fallback();
  if (typeof given === 'string' && given.trim() && !parseLedgerFilter(given)) {
    // '#knowledge/bogus': say so, and put the address back to the filter shown
    writeHash(filter);
    showNotice(`Unknown ledger filter "${given.trim()}"; showing ${filter.status}.`);
  }
  let text = '';
  let domain = '';
  let sort = null;              // { key, dir: 'ascending' | 'descending' }
  let shown = PAGE;
  let span = 1;                 // columns in the table drawn last (full-width rows span them)
  const open = new Set();       // ids whose Details row is showing
  if (filter.entry != null) open.add(filter.entry);
  const reviews = { state: promoted.length ? 'loading' : 'ok', latest: {}, error: '' };
  const awaiting = () => (reviews.state === 'ok' ? promoted.filter((e) => !reviews.latest[e.id]) : promoted);

  // ---- persistent controls (rebuilt only when counts change, so typing keeps focus)
  const defs = el('div', { hidden: true });
  const defId = (s) => `ledger-def-${String(s).replace(/[^A-Za-z0-9_-]/g, '-')}`;
  const chips = el('div', { class: 'chips', role: 'group', 'aria-label': 'Filter by status' });
  const countLine = el('p', { class: 'ledger-count', 'aria-live': 'polite' });
  const search = el('input', { type: 'search', name: 'ledger-text', placeholder: 'Filter by name, SMILES, sequence or id',
    autocomplete: 'off', id: 'ledger-text' });
  search.addEventListener('input', () => { text = search.value.trim().toLowerCase(); shown = PAGE; draw(); });
  const domains = [...new Set(entries.map((e) => e.domain).filter(Boolean))].sort();
  const domainSelect = domains.length > 1 && el('select', { name: 'ledger-domain' },
    el('option', { value: '' }, 'all domains'), domains.map((d) => el('option', { value: d }, d)));
  if (domainSelect) domainSelect.addEventListener('change', () => { domain = domainSelect.value; shown = PAGE; draw(); });
  const sortSelect = el('select', { name: 'ledger-sort' }, SORT_OPTIONS.map(([v, l]) => el('option', { value: v }, l)));
  sortSelect.addEventListener('change', () => {
    const [key, dir] = sortSelect.value.split(':');
    sort = key ? { key, dir } : null;
    draw();
  });
  const entryLine = el('div');
  const reviewNote = el('div');
  const tableSlot = el('div', { class: 'ledger-table' });

  const setFilter = (f) => {
    filter = f;
    shown = PAGE;
    if (f.entry != null) open.add(f.entry);
    writeHash(f);
    renderChips();
    draw();
  };
  function renderChips() {
    const mk = (status, label, n, cls) => el('button', { type: 'button', 'data-status': status, class: cls || null,
      'aria-pressed': String(filter.entry == null && filter.status === status), 'aria-describedby': defId(status),
      onclick: () => setFilter({ status }) }, label, ' ', el('span', { class: 'count', text: int(n) }));
    const list = [mk('all', 'all', counts.total != null ? counts.total : entries.length),
      ...statuses.filter((s) => countOf(s) > 0).map((s) => mk(s, s, countOf(s)))];
    if (promoted.length && reviews.state === 'ok') {
      const n = awaiting().length;
      const b = mk('awaiting', 'awaiting review', n, 'awaiting');
      if (n > 0) b.setAttribute('data-pending', '');
      list.push(el('span', { class: 'chips-aside' }, b));
    }
    defs.replaceChildren(...['all', ...statuses, 'awaiting'].filter((s) => STATUS_DEFS[s])
      .map((s) => el('span', { id: defId(s), text: STATUS_DEFS[s] })));
    const active = document.activeElement;
    const had = chips.contains(active) && active.dataset ? active.dataset.status : null;
    chips.replaceChildren(...list);
    if (had) { const b = chips.querySelector(`button[data-status="${had}"]`); if (b) b.focus({ preventScroll: true }); }
  }
  const clearFilters = () => {
    text = '';
    search.value = '';
    domain = '';
    if (domainSelect) domainSelect.value = '';
    setFilter({ status: 'all' });
    search.focus();
  };

  // ---- rows
  const select = () => {
    let rows;
    if (filter.entry != null) rows = entries.filter((e) => e.id === filter.entry);
    else if (filter.status === 'awaiting') rows = awaiting();
    else if (filter.status === 'all') rows = entries;
    else rows = entries.filter((e) => e.status === filter.status);
    if (domain) rows = rows.filter((e) => e.domain === domain);
    if (text) rows = rows.filter((e) => hay.get(e).includes(text));
    if (sort) {
      const sign = sort.dir === 'ascending' ? 1 : -1;
      const val = (e) => (isNum(e[sort.key]) ? e[sort.key] : null);
      rows = rows.map((e, i) => [e, i]).sort(([a, i], [b, j]) => {
        const x = val(a), y = val(b);
        if (x == null || y == null) return x == null && y == null ? i - j : (x == null ? 1 : -1);
        return x === y ? i - j : (x - y) * sign;
      }).map(([e]) => e);
    }
    return rows;
  };
  const noMatch = () => {
    const what = filter.status === 'all' ? 'entries' : filter.status === 'awaiting' ? 'entries awaiting review'
      : `${filter.status} entries`;
    if (!text && !domain) return `No ${what}.`;
    return `No ${what} match` + (text ? ` "${search.value.trim()}"` : '') + (domain ? ` in ${domain}` : '') + '.';
  };

  /* A full-width row under an entry (Details or the review form), its content in an inset panel. */
  const fullRow = (cls, id, panel) => el('tr', { class: cls, id }, el('td', { colspan: span }, panel));

  const detailRow = (e) => {
    const parent = e.parent && String(e.parent);
    const notes = Array.isArray(e.notes) ? e.notes : [];
    const supporting = Array.isArray(e.supporting) ? e.supporting : [];
    const rev = reviews.latest[e.id];
    const revNote = rev && typeof rev.note === 'string' ? rev.note.trim() : '';
    const item = (term, ...desc) => [el('dt', { text: term }), el('dd', {}, ...desc)];
    const o = e.oracle && typeof e.oracle === 'object' ? e.oracle : null;
    const panel = el('div', { class: 'entry-details inset' },
      structured(e) ? null : el('p', { class: 'entry-statement', text: String(e.statement || '') }),
      el('div', { class: 'entry-cols' },
        el('dl', { class: 'dl-grid' },
          item('id', el('code', { text: String(e.id) })),
          item('total samples', typeof e.n === 'number' && e.n > 0 ? int(e.n) : '— (not tested)'),
          lapsed(e) && item('stream BH verdict', el('span', { class: 'lapsed-note', text: LAPSED_NOTE })),
          item('pre-registered design', e.design_hash ? el('code', { text: String(e.design_hash) }) : '— (not designed yet)'),
          item('created', createdText(e.created)),
          item('source', e.op ? String(e.op) : '—'),
          item('ledger round', isNum(e.round) ? int(e.round) : '—')),
        el('dl', { class: 'dl-grid' },
          item('parent', parent
            ? el('a', { href: '#knowledge/entry/' + encodeURIComponent(parent), 'data-parent': parent,
              onclick: (ev) => { ev.preventDefault(); setFilter({ entry: parent }); } }, parent)
            : '— (an original proposal)'),
          item('notes', notes.length ? el('ul', { class: 'entry-notes' }, notes.map((n) => el('li', { text: String(n) }))) : '—'),
          item('supporting papers', supporting.length ? el('ul', { class: 'refs' }, supporting.map((k) => el('li', {}, paperLink(k)))) : '—'),
          o && item('oracle', oracleDetail(o)),
          revNote && item('review note', el('span', { class: 'prose', text: revNote })))));
    return fullRow('detail', domId(e.id), panel);
  };

  const reviewCell = (e, tr) => {
    if (e.status !== 'promoted') return '';
    if (reviews.state === 'loading') return el('span', { class: 'muted', text: '…' });
    if (reviews.state === 'error') return el('span', { class: 'sr-only', text: 'reviews not loaded' });
    let row = null;
    const mountForm = (form) => {
      if (row) { row.remove(); row = null; }
      tr.removeAttribute('data-review-open');
      if (!form) return;
      row = fullRow('review-row', null, el('div', { class: 'review-panel inset' }, form));
      tr.after(row);
      tr.setAttribute('data-review-open', '');
    };
    return reviewControls(e, reviews.latest[e.id] || null, { noteInline: false, mountForm, onSaved: (rec, entry) => {
      reviews.latest[entry.id] = rec;
      renderChips();
      const d = tableSlot.querySelector(`tr[id="${domId(entry.id)}"]`);
      if (d) d.replaceWith(detailRow(entry));
    } });
  };

  const claimCol = (e) => {
    if (structured(e)) return claimCell(e.statement, e.claim);
    const ref = Array.isArray(e.supporting) && e.supporting.length ? e.supporting[0] : null;
    return el('div', { class: 'claim-prose' }, el('span', { class: 'clamp-3', text: String(e.statement || '') }),
      ref != null ? el('p', { class: 'claim-ref' }, paperLink(ref)) : null);
  };
  const numCell = (x, fmt) => (isNum(x) ? fmt(x) : notTested());

  function draw() {
    const rows = select();
    const page = rows.slice(0, shown);
    for (const b of chips.querySelectorAll('button[data-status]')) {
      b.setAttribute('aria-pressed', String(filter.entry == null && b.dataset.status === filter.status));
    }
    sortSelect.value = sort ? `${sort.key}:${sort.dir}` : '';
    entryLine.replaceChildren(filter.entry != null
      ? el('p', { class: 'help' }, 'Showing entry ', el('code', { text: filter.entry }), ' only. ',
        el('button', { type: 'button', class: 'link', onclick: () => setFilter({ status: 'all' }) }, 'Show all entries'))
      : '');
    reviewNote.replaceChildren(reviews.state === 'error'
      ? errorBox(`Reviews could not be loaded (${reviews.error}). Review controls are hidden.`) : '');
    countLine.textContent = rows.length ? `${int(page.length)} of ${int(rows.length)} shown` : '';

    dropAnims(tableSlot);
    if (!rows.length) {
      const cleared = filter.status === 'all' && !text && !domain;
      tableSlot.replaceChildren(entries.length
        ? emptyBox(filter.entry != null ? `No entry ${filter.entry} in the ledger.`
          : el('span', {}, noMatch(), ...(cleared ? [] : [' ', el('button', { type: 'button', class: 'link', 'data-clear': '', onclick: clearFilters }, 'Clear filters')])))
        : emptyBox(['The hypothesis ledger is empty. ', el('a', { href: '#research' }, 'Start a research run'), ' to populate it.'],
          (host) => animOnce(host, 'empty-ledger')));
      return;
    }
    // One oracle for every row says nothing per row, unless it is the placeholder one (always flagged).
    const sameOracle = page.length > 1 && page.every((e) => oracleKey(e) === oracleKey(page[0]));
    const showOracle = !(sameOracle && !(page[0].oracle && page[0].oracle.kind === 'placeholder'));
    const showDomain = !constant(page, 'domain');
    const domainLabel = showDomain && showOracle ? 'Domain and oracle' : (showDomain ? 'Domain' : 'Oracle');
    const cols = [
      { key: 'status', label: 'Status', cls: 'c-status', render: (e) => (lapsed(e)
        ? [statusBadge(e.status), el('span', { class: 'lapsed-note', text: LAPSED_NOTE })]
        : statusBadge(e.status)) },
      { key: 'claim', label: 'Claim', cls: 'c-claim wide', render: claimCol },
      { key: 'details', label: 'Details', hideLabel: true, cls: 'c-details', render: (e) => {
        const isOpen = open.has(e.id);
        return el('button', { type: 'button', class: 'link', 'data-details': e.id, 'aria-expanded': String(isOpen),
          'aria-label': `Details for ${String(e.statement || e.id)}`,
          'aria-controls': isOpen ? domId(e.id) : null, onclick: (ev) => toggle(e, ev.currentTarget) }, isOpen ? 'Hide details' : 'Details');
      } },
      { key: 'p', label: 'p', short: 'p', num: true, cls: 'c-p l2', render: (e) => numCell(e.p, pval) },
      { key: 'holdout_p', label: 'Held-out p', short: 'held-out', num: true, cls: 'c-hp l2', render: (e) => numCell(e.holdout_p, pval) },
      { key: 'effect', label: 'Effect', short: 'effect', num: true, cls: 'c-effect l2', render: (e) => {
        if (!isNum(e.effect)) return notTested();
        const opp = oppositeChip(e);
        return [el('span', { class: 'effect-n', text: signedEffect(e.effect) }), opp ? ' ' : null, opp];
      } },
      (showDomain || showOracle) && { key: 'domain', label: domainLabel, cls: 'c-domain l2', render: (e) => [
        showDomain && e.domain ? el('span', { class: 'domain-name', text: String(e.domain) }) : null,
        showOracle ? [' ', oracleChip(e.oracle)] : null] },
      page.some((e) => e.status === 'promoted') && { key: 'review', label: 'Review', cls: 'c-review', render: reviewCell },
    ].filter(Boolean);
    span = cols.length;
    const head = el('tr', {}, cols.map((c) => {
      const sortable = Object.hasOwn(SORTABLE, c.key);
      const dir = sort && sort.key === c.key ? sort.dir : null;
      const th = el('th', { class: [c.num ? 'num' : '', c.cls, sortable ? 'sortable' : ''].filter(Boolean).join(' '), 'aria-sort': dir, scope: 'col' });
      if (!sortable) { th.append(c.hideLabel ? el('span', { class: 'sr-only', text: c.label }) : c.label); return th; }
      th.append(el('button', { type: 'button', class: 'link sort', 'data-sort': c.key,
        'aria-label': `Sort by ${SORTABLE[c.key]}`, onclick: () => {
          sort = { key: c.key, dir: dir === 'ascending' ? 'descending' : 'ascending' };
          draw();
          const b = tableSlot.querySelector(`button[data-sort="${c.key}"]`);
          if (b) b.focus({ preventScroll: true });
        } }, c.label));
      return th;
    }));
    const body = [];
    for (const e of page) {
      const tr = el('tr', { 'data-id': e.id, 'data-status': e.status, 'data-open': open.has(e.id) ? '' : null });
      for (const c of cols) {
        const empty = c.num && !isNum(e[c.key]);
        const td = el('td', { class: [c.num ? 'num' : '', c.cls, empty ? 'is-empty' : ''].filter(Boolean).join(' '),
          'data-label': c.label, 'data-short': c.short || null });
        td.append(...[c.render(e, tr)].flat(2).filter((x) => x != null && x !== false && x !== ''));
        tr.append(td);
      }
      body.push(tr);
      if (open.has(e.id)) body.push(detailRow(e));
    }
    const wrap = el('div', { class: 'table-wrap', role: 'region', tabindex: 0,
      'aria-label': `Hypothesis ledger: ${int(page.length)} of ${int(rows.length)} entries` },
      el('table', {}, el('thead', {}, head), el('tbody', {}, body)));
    const remaining = rows.length - page.length;
    const more = remaining > 0 && el('button', { type: 'button', 'data-more': '', onclick: () => {
      shown += PAGE;
      draw();
      const next = tableSlot.querySelector('button[data-more]');
      (next || tableSlot.querySelector('.table-wrap')).focus({ preventScroll: true });
    } }, `Show ${int(Math.min(PAGE, remaining))} more (${int(remaining)} remaining)`);
    tableSlot.replaceChildren(wrap, more || '');

    function toggle(e, button) {
      const tr = button.closest('tr');
      const d = tableSlot.querySelector(`tr[id="${domId(e.id)}"]`);
      if (open.has(e.id)) {
        open.delete(e.id);
        if (d) d.remove();
        tr.removeAttribute('data-open');
        button.setAttribute('aria-expanded', 'false');
        button.removeAttribute('aria-controls');
        button.textContent = 'Details';
      } else {
        open.add(e.id);
        // under the review form when one is open for this entry, so the form stays next to its buttons
        const next = tr.nextSibling;
        const anchor = next && next.classList && next.classList.contains('review-row') ? next : tr;
        anchor.after(detailRow(e));
        tr.setAttribute('data-open', '');
        button.setAttribute('aria-expanded', 'true');
        button.setAttribute('aria-controls', domId(e.id));
        button.textContent = 'Hide details';
      }
    }
  }

  if (promoted.length) {
    const given = opts.reviews;
    const load = given && typeof given === 'object' ? Promise.resolve(given) : fetchReviews();
    load.then((body) => {
      reviews.state = 'ok';
      reviews.latest = body && body.latest && typeof body.latest === 'object' ? { ...body.latest } : {};
    }, (err) => {
      reviews.state = 'error';
      reviews.error = err && err.message ? err.message : String(err);
    }).then(() => { renderChips(); draw(); });
  }
  renderChips();
  draw();

  const intro = el('p', { class: 'ledger-intro', text: INTRO });
  if (!entries.length) return el('div', { class: 'stack ledger' }, intro, tableSlot);
  const legendStatuses = ['all', ...statuses.filter((s) => countOf(s) > 0)];
  if (promoted.length) legendStatuses.push('awaiting');
  const item = (term, desc) => [el('dt', {}, term), el('dd', { text: desc })];
  const legend = el('details', { class: 'ledger-legend' },
    el('summary', { text: 'What the columns and statuses mean' }),
    el('div', {},
      el('dl', { class: 'dl-grid' },
        legendStatuses.flatMap((s) => item(s === 'all' || s === 'awaiting' ? (s === 'all' ? 'all' : 'awaiting review') : statusBadge(s),
          STATUS_DEFS[s] || s)),
        item('source', OP_LEGEND),
        item('ledger round', ROUND_DEF),
        NUMBER_DEFS.flatMap(([t, d]) => item(t, d)),
        item('review', REVIEW_NOTE),
        promoted.length ? item(PROMOTED_REJECTED[0], PROMOTED_REJECTED[1]) : null)));
  return el('div', { class: 'stack ledger' },
    intro,
    el('div', { class: 'ledger-filterbar' }, chips, countLine), defs,
    el('div', { class: 'ledger-fields' },
      el('div', { class: 'field grow' }, el('label', { for: 'ledger-text', text: 'Filter' }), search),
      domainSelect ? el('label', { class: 'field' }, el('span', { text: 'Domain' }), domainSelect) : null,
      el('label', { class: 'field' }, el('span', { text: 'Sort' }), sortSelect)),
    legend, entryLine, reviewNote, tableSlot);
}
