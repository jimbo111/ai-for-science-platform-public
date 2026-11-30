/* The hypothesis ledger on the Knowledge screen: ledgerView(ledger, opts) renders the /ledger body.

   - Status legend, then filter chips: 'all', one per status present, and 'awaiting review'
     (promoted entries with no recorded review). The default filter is 'promoted' when the ledger
     has promoted entries, otherwise 'all'.
   - The filter lives in the hash as '#knowledge/<filter>' (<filter> is 'all', a status, 'awaiting'
     or 'entry/<id>'). ledgerView reads it from opts.filter when given, else from location.hash when
     that is a '#knowledge/...' hash (an unknown filter there falls back to the default, rewrites
     the hash and says so in a notice); choosing a filter rewrites the hash with history.replaceState,
     only while the hash is a '#knowledge' one, so no hashchange fires. opts may instead be the
     Knowledge screen's route argument as a string (knowledge.js passes it): the live
     '#knowledge/...' hash still wins, since it holds the filter last chosen here and a refresh
     must keep it, and the string is the filter when the hash names none.
   - A text filter (matches the statement), a domain select (when there is more than one domain),
     and p / effect / ledger round headers that sort (buttons inside the th, named 'Sort by ...',
     aria-sort on the sorted one; entries without a value sort last either way). 'ledger round' is
     the round counter over all runs in the data directory, from 0 (OP_LEGEND says so).
   - 50 rows at a time, then 'Show 50 more (N remaining)'.
   - Each row has a 'Details' button (beside the claim, named after it) that toggles a row below
     it: the sample count (e.n, the total over all arms and controls, not a per-arm figure), the pre-registered design hash, the parent
     entry (a link that filters to it), the notes, the supporting papers (http(s) URLs, arXiv ids
     and DOIs as links through safeHref, anything else as plain text), and when it was created.
   - The effect is signed (claims.js signedEffect) and carries the 'opposite direction observed'
     chip (oppositeChip) when the arm scored lower than the control with p above 0.95.
   - An 'oracle' column through oracleChip, left out when every row has the same oracle and it is
     not the placeholder one.
   - Promoted rows get reviewControls from reviews.js, joined by entry id with GET /reviews
     (fetched here unless opts.reviews, a GET /reviews body, is given). REVIEW_NOTE (a review
     records a human decision and does not change the statistics) is printed once above the table.
   - A promoted entry whose bh_significant is false (the later, larger stream no longer BH-rejects
     it; reasoning/ledger.py summary() counts it as 'promoted_not_significant') carries the note
     LAPSED_NOTE next to its status badge and in its Details row. true or null shows no note.
   - An empty ledger shows only the intro and an empty box that links to #research, beside the
     empty-ledger animation (results.js animOnce: it plays once per page session, then stands on
     its last frame); no filters. A filter that matches nothing gets the plain text 'No entries
     match.' only. */
import { el, num, int, pval, toMs, safeHref, extLink, emptyBox, errorBox, badge, oracleChip, constant, dropAnims, showNotice, ARXIV_ID } from './dom.js';
import { claimCell, signedEffect, oppositeChip } from './claims.js';
import { reviewControls, fetchReviews, REVIEW_NOTE } from './reviews.js';
import { animOnce } from './results.js';

// ---------- Knowledge: hypothesis ledger ----------
export const LEDGER_STATUSES = ['promoted', 'supported', 'unsupported', 'refuted', 'designed', 'untestable', 'duplicate', 'proposed'];
export const PAGE = 50;
export const STATUS_LEGEND = 'promoted = BH-significant and replicated (in silico) · unsupported = not significant yet · '
  + 'refuted = did not replicate · designed = pre-registered, untested';
export const OP_LEGEND = 'source: domain = proposed by the domain generator; evolve / refine = derived from an earlier claim; '
  + 'generate = proposed from the papers. ledger round = round counter over all runs in this data directory, starting at 0.';
const INTRO = 'Every hypothesis the research program has proposed, with its test results. A promoted claim passed the '
  + 'in-silico statistical gate and waits for a person to approve or reject it.';
export const LAPSED_NOTE = 'no longer BH-significant over the whole stream';
const lapsed = (e) => e.status === 'promoted' && e.bh_significant === false;
const SORTABLE = { p: 'p-value', effect: 'effect', round: 'ledger round' };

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

/* Local date and time 'YYYY-MM-DD hh:mm' ('—' when t is not a time). */
export function createdText(t) {
  const ms = toMs(t);
  if (ms == null || !isFinite(ms)) return '—';
  const d = new Date(ms);
  if (isNaN(d.getTime())) return '—';
  const two = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`;
}

const oracleKey = (e) => (e.oracle && typeof e.oracle === 'object' ? `${e.oracle.kind || ''}|${e.oracle.name || ''}` : '');
const domId = (id) => 'ledger-detail-' + String(id).replace(/[^A-Za-z0-9_-]/g, '-');

export function ledgerView(ledger, opts) {
  if (typeof opts === 'string') { const h = hashArg(); opts = { filter: h != null ? h : opts }; }
  opts = opts && typeof opts === 'object' ? opts : {};
  const entries = Array.isArray(ledger && ledger.entries) ? ledger.entries : [];
  const counts = (ledger && ledger.counts) || {};
  const countOf = (s) => (counts[s] != null ? counts[s] : entries.filter((e) => e.status === s).length);
  const promoted = entries.filter((e) => e.status === 'promoted');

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
  const open = new Set();       // ids whose Details row is showing
  if (filter.entry != null) open.add(filter.entry);
  const reviews = { state: promoted.length ? 'loading' : 'ok', latest: {}, error: '' };
  const awaiting = () => (reviews.state === 'ok' ? promoted.filter((e) => !reviews.latest[e.id]) : promoted);

  // ---- persistent controls (rebuilt only when counts change, so typing keeps focus)
  const chips = el('div', { class: 'chips', role: 'group', 'aria-label': 'Filter by status' });
  const search = el('input', { type: 'search', name: 'ledger-text', placeholder: 'Filter by claim text', autocomplete: 'off' });
  search.addEventListener('input', () => { text = search.value.trim().toLowerCase(); shown = PAGE; draw(); });
  const domains = [...new Set(entries.map((e) => e.domain).filter(Boolean))].sort();
  const domainSelect = domains.length > 1 && el('select', { name: 'ledger-domain' },
    el('option', { value: '' }, 'all domains'), domains.map((d) => el('option', { value: d }, d)));
  if (domainSelect) domainSelect.addEventListener('change', () => { domain = domainSelect.value; shown = PAGE; draw(); });
  const entryLine = el('div');
  const reviewNote = el('div');
  const countLine = el('p', { class: 'help', 'aria-live': 'polite' });
  const tableSlot = el('div');

  const setFilter = (f) => {
    filter = f;
    shown = PAGE;
    if (f.entry != null) open.add(f.entry);
    writeHash(f);
    renderChips();
    draw();
  };
  function renderChips() {
    const mk = (status, label, n) => el('button', { type: 'button', 'data-status': status,
      'aria-pressed': String(filter.status === status), onclick: () => setFilter({ status }) }, `${label} ${int(n)}`);
    const list = [mk('all', 'all', counts.total != null ? counts.total : entries.length),
      ...LEDGER_STATUSES.filter((s) => countOf(s) > 0).map((s) => mk(s, s, countOf(s)))];
    if (promoted.length && reviews.state === 'ok') list.push(mk('awaiting', 'awaiting review', awaiting().length));
    const had = chips.contains(document.activeElement) ? document.activeElement.dataset.status : null;
    chips.replaceChildren(...list);
    if (had) { const b = [...chips.children].find((c) => c.dataset.status === had); if (b) b.focus({ preventScroll: true }); }
  }

  // ---- rows
  const select = () => {
    let rows;
    if (filter.entry != null) rows = entries.filter((e) => e.id === filter.entry);
    else if (filter.status === 'awaiting') rows = awaiting();
    else if (filter.status === 'all') rows = entries;
    else rows = entries.filter((e) => e.status === filter.status);
    if (domain) rows = rows.filter((e) => e.domain === domain);
    if (text) rows = rows.filter((e) => String(e.statement || '').toLowerCase().includes(text));
    if (sort) {
      const sign = sort.dir === 'ascending' ? 1 : -1;
      const val = (e) => (typeof e[sort.key] === 'number' && isFinite(e[sort.key]) ? e[sort.key] : null);
      rows = rows.map((e, i) => [e, i]).sort(([a, i], [b, j]) => {
        const x = val(a), y = val(b);
        if (x == null || y == null) return x == null && y == null ? i - j : (x == null ? 1 : -1);
        return x === y ? i - j : (x - y) * sign;
      }).map(([e]) => e);
    }
    return rows;
  };

  const reviewCell = (e) => {
    if (e.status !== 'promoted') return '';
    if (reviews.state === 'loading') return el('span', { class: 'muted', text: '…' });
    if (reviews.state === 'error') return '—';
    return reviewControls(e, reviews.latest[e.id] || null, { onSaved: (rec, entry) => {
      reviews.latest[entry.id] = rec;
      renderChips();
    } });
  };

  const detailRow = (e, span) => {
    const id = domId(e.id);
    const parent = e.parent && String(e.parent);
    const notes = Array.isArray(e.notes) ? e.notes : [];
    const supporting = Array.isArray(e.supporting) ? e.supporting : [];
    const item = (term, ...desc) => [el('dt', { text: term }), el('dd', {}, ...desc)];
    const paper = (k) => { const href = supportHref(k); return href ? extLink(href, String(k)) : el('span', { text: String(k) }); };
    return el('tr', { class: 'detail', id },
      el('td', { colspan: span },
        el('dl', { class: 'detail-list' },
          item('id', el('code', { text: String(e.id) })),
          item('total samples', typeof e.n === 'number' && e.n > 0 ? int(e.n) : '— (not tested)'),
          lapsed(e) && item('stream BH verdict', el('span', { class: 'lapsed-note', text: LAPSED_NOTE })),
          item('pre-registered design', e.design_hash ? el('code', { text: String(e.design_hash) }) : '— (not designed yet)'),
          item('parent', parent
            ? el('a', { href: '#knowledge/entry/' + encodeURIComponent(parent), 'data-parent': parent,
              onclick: (ev) => { ev.preventDefault(); setFilter({ entry: parent }); } }, parent)
            : '— (an original proposal)'),
          item('notes', notes.length ? el('ul', {}, notes.map((n) => el('li', { text: String(n) }))) : '—'),
          item('supporting papers', supporting.length ? el('ul', {}, supporting.map((k) => el('li', {}, paper(k)))) : '—'),
          item('created', createdText(e.created)))));
  };

  function draw() {
    const rows = select();
    const page = rows.slice(0, shown);
    for (const b of chips.children) b.setAttribute('aria-pressed', String(filter.entry == null && b.dataset.status === filter.status));
    entryLine.replaceChildren(filter.entry != null
      ? el('p', { class: 'help' }, 'Showing entry ', el('code', { text: filter.entry }), ' only. ',
        el('button', { type: 'button', class: 'link', onclick: () => setFilter({ status: 'all' }) }, 'Show all entries'))
      : '');
    reviewNote.replaceChildren(reviews.state === 'error' ? errorBox(`Reviews could not be loaded (${reviews.error}). Review controls are hidden.`)
      : (page.some((e) => e.status === 'promoted') ? el('p', { class: 'help', text: REVIEW_NOTE }) : ''));
    countLine.textContent = rows.length ? `${int(page.length)} of ${int(rows.length)} matching entries shown.` : '';
    countLine.hidden = !rows.length;

    dropAnims(tableSlot);
    if (!rows.length) {
      tableSlot.replaceChildren(entries.length
        ? emptyBox(filter.entry != null ? `No entry ${filter.entry} in the ledger.` : 'No entries match.')
        : emptyBox(['The hypothesis ledger is empty. ', el('a', { href: '#research' }, 'Start a research run'), ' to populate it.'],
          (host) => animOnce(host, 'empty-ledger')));
      return;
    }
    // One oracle for every row says nothing per row, unless it is the placeholder one (always flagged).
    const sameOracle = page.length > 1 && page.every((e) => oracleKey(e) === oracleKey(page[0]));
    const showOracle = !(sameOracle && !(page[0].oracle && page[0].oracle.kind === 'placeholder'));
    const cols = [
      { key: 'status', label: 'status', render: (e) => (lapsed(e)
        ? el('span', {}, badge(e.status), ' ', el('span', { class: 'muted lapsed-note', text: LAPSED_NOTE }))
        : badge(e.status)) },
      { key: 'claim', label: 'claim', cls: 'wide', render: (e) => claimCell(e.statement, e.claim) },
      { key: 'details', label: '', render: (e) => {
        const isOpen = open.has(e.id);
        return el('button', { type: 'button', class: 'link', 'data-details': e.id, 'aria-expanded': String(isOpen),
          'aria-label': `Details for ${String(e.statement || e.id)}`,
          'aria-controls': isOpen ? domId(e.id) : null, onclick: (ev) => toggle(e, ev.currentTarget) }, 'Details');
      } },
      { key: 'p', label: 'p', num: true, render: (e) => pval(e.p) },
      { key: 'holdout_p', label: 'held-out p', num: true, render: (e) => pval(e.holdout_p) },
      { key: 'effect', label: 'effect', num: true, render: (e) => {
        const opp = oppositeChip(e);
        return el('span', {}, signedEffect(e.effect), opp ? ' ' : null, opp);
      } },
      { key: 'round', label: 'ledger round', num: true, render: (e) => int(e.round) },
      { key: 'op', label: 'source', render: (e) => e.op || '—' },
      !constant(page, 'domain') && { key: 'domain', label: 'domain', render: (e) => e.domain || '—' },
      showOracle && { key: 'oracle', label: 'oracle', render: (e) => oracleChip(e.oracle) || '—' },
      page.some((e) => e.status === 'promoted') && { key: 'review', label: 'review', cls: 'review-cell', render: reviewCell },
    ].filter(Boolean);
    const span = cols.length;
    const head = el('tr', {}, cols.map((c) => {
      const sortable = Object.hasOwn(SORTABLE, c.key);
      const dir = sort && sort.key === c.key ? sort.dir : null;
      const th = el('th', { class: c.num ? 'num' : null, 'aria-sort': dir, scope: 'col' });
      if (!sortable) { th.append(c.label || el('span', { class: 'sr-only', text: 'details' })); return th; }
      th.append(el('button', { type: 'button', class: 'link', 'data-sort': c.key,
        title: `Sort by ${SORTABLE[c.key]}`, 'aria-label': `Sort by ${SORTABLE[c.key]}`, onclick: () => {
          sort = { key: c.key, dir: dir === 'ascending' ? 'descending' : 'ascending' };
          draw();
          const b = tableSlot.querySelector(`button[data-sort="${c.key}"]`);
          if (b) b.focus({ preventScroll: true });
        } }, c.label, dir ? (dir === 'ascending' ? ' ▲' : ' ▼') : ''));
      return th;
    }));
    const body = [];
    for (const e of page) {
      const tr = el('tr', { 'data-id': e.id }, cols.map((c) => el('td', { class: [c.num ? 'num' : '', c.cls || ''].filter(Boolean).join(' ') || null }, c.render(e))));
      body.push(tr);
      if (open.has(e.id)) body.push(detailRow(e, span));
    }
    const tbody = el('tbody', {}, body);
    const wrap = el('div', { class: 'table-wrap', role: 'region', tabindex: 0,
      'aria-label': `Hypothesis ledger: ${int(page.length)} of ${int(rows.length)} entries` },
      el('table', {}, el('thead', {}, head), tbody));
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
      if (open.has(e.id)) {
        open.delete(e.id);
        const d = tr.nextSibling;
        if (d && d.classList && d.classList.contains('detail')) d.remove();
        button.setAttribute('aria-expanded', 'false');
        button.removeAttribute('aria-controls');
      } else {
        open.add(e.id);
        tr.after(detailRow(e, span));
        button.setAttribute('aria-expanded', 'true');
        button.setAttribute('aria-controls', domId(e.id));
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

  if (!entries.length) return el('div', { class: 'stack' }, el('p', { class: 'muted', text: INTRO }), tableSlot);
  return el('div', { class: 'stack ledger' },
    el('p', { class: 'muted', text: INTRO }),
    el('p', { class: 'help', text: STATUS_LEGEND }),
    chips,
    el('div', { class: 'row' },
      el('label', { class: 'field grow' }, el('span', { text: 'Claim text' }), search),
      domainSelect ? el('label', { class: 'field' }, el('span', { text: 'Domain' }), domainSelect) : null),
    el('p', { class: 'help', text: OP_LEGEND }), entryLine, reviewNote, countLine, tableSlot);
}
