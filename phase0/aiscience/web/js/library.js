/* Library screen: corpus search and corpus statistics. */
import { safeHref, el, extLink, int, isNum, fixAcronyms, humanise, errorBox, emptyBox, pendingText, chip, screenHead, section, field, numberInput, table, plainTitle, reducedMotion } from './dom.js';
import { api } from './api.js';
import { wireForm, wholeNumber, requiredText, clipText } from './forms.js';

// ---------- Library ----------
/* Labelled horizontal bars as a list (ul/li), so a screen reader announces the item count and
   reads each label with its count. The list reset is inline because styles.css has no ul.bars
   rule; each row is the div that `.bars div` lays out. With `pick` ({idOf, pressed, onPick}) each
   label is a toggle button (data-category = idOf(item), aria-pressed = pressed(item)) that calls
   onPick(item). */
export function barList(items, labelOf, countOf, pick = null) {
  const max = Math.max(1, ...items.map(countOf));
  const label = (it) => (pick ? el('button', { type: 'button', class: 'link', 'data-category': pick.idOf(it),
    'aria-pressed': String(!!pick.pressed(it)), onclick: () => pick.onPick(it) }, labelOf(it)) : el('span', { text: labelOf(it) }));
  return el('ul', { class: 'bars', style: 'list-style:none;margin:0;padding:0' }, items.map((it) => el('li', {}, el('div', {},
    label(it), el('i', { style: `width:${(countOf(it) / max) * 100}%` }), el('span', { text: int(countOf(it)) })))));
}
// A wider span than this means a bad year in the metadata: the chart then draws only the years
// present instead of hundreds of empty columns.
const MAX_FILLED_SPAN = 200;
const LABEL_GAP_PX = 4;
/* Papers per year as a bar chart plus the same numbers in a 'Show as table' disclosure.
   - The axis is linear: a year missing between the first and the last gets a zero bar.
   - Labels: the first year, every year divisible by 5, the peak year and the last; once laid
     out, a middle label that would overlap its kept neighbour or the last label (by measured
     width) is hidden, except the peak year's, which hides the labels it would overlap.
   - A year after the current one is drawn muted, titled as a future-dated record.
   - The chart is one image to assistive technology, named by its range and peak; the table
     carries every year. */
export function yearChart(years) {
  const given = new Map();
  for (const y of Array.isArray(years) ? years : []) {
    const year = y ? Number(y.year) : NaN;
    if (y && y.year != null && Number.isInteger(year)) given.set(year, (given.get(year) || 0) + (Number(y.count) || 0));
  }
  const present = [...given.keys()].sort((a, b) => a - b);
  if (!present.length) return emptyBox('No year data.');
  const first = present[0];
  const last = present[present.length - 1];
  const span = last - first + 1;
  const list = span <= MAX_FILLED_SPAN ? Array.from({ length: span }, (_, i) => first + i) : present;
  const rows = list.map((year) => ({ year, count: given.get(year) || 0 }));
  const max = Math.max(1, ...rows.map((r) => r.count));
  const peak = rows.reduce((a, b) => (b.count > a.count ? b : a));
  const thisYear = new Date(Date.now()).getFullYear();
  const labels = [];
  let peakLabel = null;
  const chart = el('div', { class: 'years', role: 'img', 'aria-label': `Papers by year, ${first}-${last}, peak ${peak.year} with ${int(peak.count)}` },
    rows.map((r, i) => {
      const future = r.year > thisYear;
      const isPeak = r === peak;
      const kept = i === 0 || i === rows.length - 1 || r.year % 5 === 0 || isPeak;
      const label = el('span', { text: String(r.year), style: kept ? null : 'visibility:hidden' });
      if (kept) labels.push(label);
      if (isPeak) peakLabel = label;
      const title = `${r.year}: ${int(r.count)} papers` + (future ? '. Future-dated record: check metadata' : '');
      return el('div', { class: future ? 'future' : null, title },
        el('i', { style: `height:${(r.count / max) * 100}%` + (future ? ';opacity:0.4' : '') }), label);
    }));
  const relabel = () => {
    labels.forEach((l) => { l.style.visibility = 'visible'; });
    const boxes = labels.map((l) => l.getBoundingClientRect());
    if (!boxes.length || boxes.every((b) => b.width === 0)) return;     // not laid out yet
    const end = boxes[boxes.length - 1];
    const pi = labels.indexOf(peakLabel);
    const pb = pi >= 0 ? boxes[pi] : null;
    const overlaps = (a, b) => a.left < b.right + LABEL_GAP_PX && b.left < a.right + LABEL_GAP_PX;
    let prev = null;
    labels.forEach((l, i) => {
      const b = boxes[i];
      if (i === pi) { prev = b; return; }                   // the peak year's label always shows
      const middle = i > 0 && i < labels.length - 1;
      const hitsPeak = pb && overlaps(b, pb);
      if (hitsPeak || (middle && ((prev && b.left < prev.right + LABEL_GAP_PX) || b.right + LABEL_GAP_PX > end.left))) l.style.visibility = 'hidden';
      else prev = b;
    });
  };
  new ResizeObserver(relabel).observe(chart);
  const data = el('details', {}, el('summary', { text: 'Show as table' }),
    table([{ label: 'Year', render: (r) => String(r.year) + (r.year > thisYear ? ' (future-dated)' : '') },
      { label: 'Papers', num: true, render: (r) => int(r.count) }], rows.map((r) => ({ data: r })), 'Papers by year, as a table'));
  return el('div', { class: 'stack year-chart' }, chart, data);
}
/* The number beside a hit: the fused retrieval score, which orders the results but is not a
   relevance judgement. /corpus/search runs no LLM relevance step (relevance is null), so no
   relevance figure is shown. An exact identifier hit has no score; it says how it was found. */
function hitScore(h) {
  if (h.exact) return chip('exact identifier match', 'chip-accent');
  if (!isNum(h.score)) return null;
  return el('span', { title: 'Fused retrieval score (rank-based). It orders the results; it is not a relevance judgement.' },
    'retrieval score ', el('b', { text: h.score.toFixed(3) }));
}
/* A search hit: the title (a new-tab link when the url is an absolute http(s) address), year,
   venue and score, the authors (the server sends the first three and 'et al.'), the passage and
   the category labels (the server's category_labels, else the humanised ids). */
const same = (a, b) => String(a || '').trim().toLowerCase().replace(/\s+/g, ' ') === String(b || '').trim().toLowerCase().replace(/\s+/g, ' ');
export function hitCard(h) {
  const cats = Array.isArray(h.categories) ? h.categories : [];
  const labels = Array.isArray(h.category_labels) ? h.category_labels : [];
  const title = plainTitle(h.title || h.key || 'Untitled');
  const authors = typeof h.authors === 'string' ? h.authors.trim() : (Array.isArray(h.authors) ? h.authors.filter(Boolean).join(', ') : '');
  return el('article', { class: 'card hit' },
    el('h3', {}, safeHref(h.url) ? extLink(safeHref(h.url), title) : title),
    el('div', { class: 'meta' }, h.year != null && el('span', { text: String(h.year) }), h.venue && el('span', { text: h.venue }), hitScore(h)),
    authors ? el('p', { class: 'muted authors', text: authors }) : null,
    // A titles-only record's passage is its title: the card does not print it twice.
    h.snippet && !same(h.snippet, h.title) && el('p', { class: 'snippet', text: h.snippet }),
    cats.length ? el('div', { class: 'chips' }, cats.map((c, i) => chip(labels[i] ? fixAcronyms(labels[i]) : humanise(c)))) : null);
}
export const NO_MATCH = 'No matching papers.';
export const FILTER_SHORT = 'None of the papers that match this query best are in this category. Try a more specific query.';
export const SEARCH_MAX_K = 30;            // GET /corpus/search answers 422 above this
export const SEARCH_HELP = 'Searches by keywords and by meaning. A DOI or arXiv id finds that exact paper.';
export const ECHO_STATUS_MAX = 80;
/* The no-match sentence: no word of the query occurs in any retrieved paper (the server's
   no_match). */
export const noMatchText = (q) => `Nothing in the corpus matches “${q}”`;
const papers = (n) => `${n} ${n === 1 ? 'paper' : 'papers'}`;
/* The status line for a finished search, read out by the form's live region: 'N papers found'
   (with ' in <category>' under a category filter), the no-match sentence (the query cut to
   ECHO_STATUS_MAX characters) when the server found nothing that matches, or NO_MATCH for no hits. */
export const searchSummary = (count, noMatch = false, q = '', category = '') =>
  (noMatch ? `${noMatchText(clipText(q, ECHO_STATUS_MAX))}.`
    : (count ? `${papers(count)} found${category ? ` in ${category}` : ''}` : NO_MATCH));
/* The result of one search. r is the /corpus/search body ({query, no_match, filter_exhausted,
   hits}); filter is the active category filter ({id, label}) or null. Each h2 takes programmatic
   focus (tabindex -1), so a category change can move focus to the new results.
   - An exact identifier hit first: the h2 'Paper with identifier “q”' and that paper alone; the
     other hits, if any, in a closed 'Other results' details element.
   - Hits: an h2 'N papers for “q”' (with ' in <category>' under a filter), then the cards.
   - No hits: the same h2 and the NO_MATCH box, or under a filter FILTER_SHORT.
   - no_match: the h2 is the no-match sentence and the hits, which are only the closest papers by
     meaning, sit inside a closed details element. */
const heading = (sec) => { const h = sec.querySelector('h2'); if (h) h.setAttribute('tabindex', '-1'); return sec; };
export function searchResults(r, q, filter) {
  const hits = Array.isArray(r.hits) ? r.hits : [];
  const query = typeof r.query === 'string' && r.query ? r.query : q;
  const scope = filter ? ` in ${filter.label}` : '';
  if (r.no_match) {
    return heading(section(noMatchText(query) + scope,
      hits.length ? el('p', { class: 'muted', text: 'No paper contains these words. The closest papers by meaning:' }) : null,
      hits.length ? el('details', { class: 'nearest' }, el('summary', { text: `Show ${papers(hits.length)}` }),
        el('div', { class: 'stack' }, hits.map(hitCard))) : null));
  }
  if (hits.length && hits[0].exact) {
    const rest = hits.slice(1);
    return heading(section(`Paper with identifier “${query}”`, hitCard(hits[0]),
      rest.length ? el('details', { class: 'others' }, el('summary', { text: `Other results (${papers(rest.length)})` }),
        el('div', { class: 'stack' }, rest.map(hitCard))) : null));
  }
  // The h2 puts the results into heading navigation between the h1 and the hit cards' h3s.
  return heading(section(`${papers(hits.length)} for “${query}”${scope}`,
    hits.length ? el('div', { class: 'stack' }, hits.map(hitCard)) : emptyBox(filter ? FILTER_SHORT : NO_MATCH)));
}
/* Source ids as the collector writes them, with their usual names. */
export const SOURCE_NAMES = { arxiv: 'arXiv', pubmed: 'PubMed', openalex: 'OpenAlex', biorxiv: 'bioRxiv', medrxiv: 'medRxiv',
  curated: 'Curated list', chemrxiv: 'ChemRxiv', crossref: 'Crossref', semanticscholar: 'Semantic Scholar', unknown: 'Unknown' };
export const sourceName = (id) => (Object.hasOwn(SOURCE_NAMES, String(id).toLowerCase()) ? SOURCE_NAMES[String(id).toLowerCase()] : String(id));
export const TITLES_ONLY_LINE = 'This copy of the corpus has titles and metadata only; abstracts are not included (see papers/DATA-NOTICE.md).';
/* The Library screen: the search form (with the active category filter as a removable chip), the
   results, and the corpus statistics. Each category bar is a button: it sets the category filter
   and re-runs the query in the field (an empty field is focused instead); pressing the active
   category again, or the chip's remove button, clears the filter. */
export function renderLibrary(main) {
  const stats = el('div', { class: 'stack' }, pendingText('Loading corpus statistics…'));
  const qInput = el('input', { type: 'search', name: 'q', required: true, placeholder: 'Search the corpus…', 'aria-describedby': 'library-help' });
  const k = numberInput('k', 10, { min: 1, max: SEARCH_MAX_K, required: true });
  const submit = el('button', { type: 'submit', class: 'primary', text: 'Search' });
  const status = el('span');
  const filterSlot = el('div', { class: 'row filter' });
  const results = el('div', { class: 'stack' });
  const form = el('form', {}, el('div', { class: 'row' }, field('Query', qInput, 'grow'), field('Number of results', k), el('div', { class: 'form-actions' }, submit, status)),
    el('p', { class: 'help', id: 'library-help', text: SEARCH_HELP }), filterSlot);
  let filter = null;                       // { id, label } of the active category filter
  let focusResults = false;                // a category change: focus the new results' heading
  const rerun = () => {
    if (String(qInput.value || '').trim()) { focusResults = true; form.requestSubmit(); }
    else qInput.focus();
  };
  const setFilter = (next) => {
    filter = next;
    filterSlot.replaceChildren(...(filter ? [el('span', { class: 'chip chip-accent' }, `Category: ${filter.label} `,
      el('button', { type: 'button', class: 'link', 'aria-label': `Remove the category filter ${filter.label}`, onclick: () => {
        setFilter(null);
        qInput.focus({ preventScroll: true });   // the button is gone: focus goes to the query, not <body>
        rerun();
      } }, 'Remove'))] : []));
    for (const b of stats.querySelectorAll('button[data-category]')) b.setAttribute('aria-pressed', String(!!filter && b.getAttribute('data-category') === filter.id));
  };
  form.addEventListener('apierror', (e) => results.replaceChildren(errorBox(e.detail)));
  wireForm(form, submit, status, async (fd, { signal }) => {
    const wantFocus = focusResults;
    focusResults = false;
    const q = requiredText(fd, 'q', { empty: 'Enter a search query.' }, qInput);
    const n = wholeNumber(fd, 'k', 'Number of results', 1, SEARCH_MAX_K);
    const active = filter;
    const cat = active ? `&category=${encodeURIComponent(active.id)}` : '';
    const r = await api(`/corpus/search?q=${encodeURIComponent(q)}&k=${n}${cat}`, undefined, { signal });
    const hits = Array.isArray(r.hits) ? r.hits : [];
    results.replaceChildren(searchResults(r, q, active));
    if (wantFocus) {
      const h = results.querySelector('h2');
      if (h) { h.scrollIntoView({ block: 'start', behavior: reducedMotion ? 'auto' : 'smooth' }); h.focus({ preventScroll: true }); }
    }
    return searchSummary(hits.length, !!r.no_match, typeof r.query === 'string' && r.query ? r.query : q, active ? active.label : '');
  });
  main.append(screenHead('Library', 'The papers on this server. Answers and hypotheses cite only these.'), form, results, stats);

  const catLabel = (c) => (c.label ? fixAcronyms(c.label) : humanise(c.id));
  const refresh = () => api('/corpus/stats').then((s) => {
    const cats = (Array.isArray(s.categories) ? s.categories : []).slice().sort((a, b) => (b.count || 0) - (a.count || 0));
    const sources = Array.isArray(s.sources) ? s.sources : [];
    const tile = (n, l) => el('div', { class: 'tile' }, el('div', { class: 'n', text: int(n) }), el('div', { class: 'l', text: l }));
    // replaceChildren would print a null as the text 'null': the Sources section is left out instead.
    const titlesOnly = Number(s.papers) > 0 && s.with_abstract === 0;
    stats.replaceChildren(...[
      section('Corpus', el('div', { class: 'tiles' }, tile(s.papers, 'papers'), titlesOnly ? null : tile(s.with_abstract, 'with an abstract'),
        tile(s.recent_2025, 'published 2025 or later'), tile(s.chunks, 'passages indexed')),
      titlesOnly ? el('p', { class: 'help titles-only', text: TITLES_ONLY_LINE }) : null),
      section('Categories', cats.length ? [el('p', { class: 'help', text: 'Select a category to filter the search; select it again to clear the filter.' }),
        barList(cats, catLabel, (c) => c.count || 0, { idOf: (c) => String(c.id), pressed: (c) => !!filter && filter.id === String(c.id),
          onPick: (c) => { setFilter(filter && filter.id === String(c.id) ? null : { id: String(c.id), label: catLabel(c) }); rerun(); } })] : emptyBox('No categories.')),
      section('Papers by year', yearChart(Array.isArray(s.years) ? s.years : [])),
      sources.length ? section('Sources', barList(sources, (x) => sourceName(x.source), (x) => x.count || 0)) : null].filter(Boolean));
  }).catch((err) => stats.replaceChildren(errorBox(err.message)));
  return { focus: qInput, refresh };
}
