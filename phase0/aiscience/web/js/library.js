/* Library screen: corpus search and corpus statistics. */
import { ARXIV_ID, safeHref, el, extLink, int, isNum, fixAcronyms, humanise, errorBox, emptyBox, pendingText, chip, screenHead, section, field, table, plainTitle, prefersReducedMotion } from './dom.js';
import { api } from './api.js';
import { lastHealth } from './health.js';
import { wireForm, requiredText, clipText, clearFieldErrors } from './forms.js';

// ---------- Library ----------
/* Labelled horizontal bars as a list (ul.bars > li > div: label, track with the bar, count), so a
   screen reader announces the item count and reads each label with its count; styles.css lays
   the row out and resets the list. With `pick` ({idOf, pressed, onPick}) each label is a toggle
   button (data-category = idOf(item), aria-pressed = pressed(item), the full label also as its
   title, since a long one is cut with an ellipsis on wide screens) that calls onPick(item). A
   pressed row also carries the class 'pressed'. */
export function barList(items, labelOf, countOf, pick = null) {
  const max = Math.max(1, ...items.map(countOf));
  const label = (it) => (pick ? el('button', { type: 'button', class: 'link bar-label', 'data-category': pick.idOf(it), title: labelOf(it),
    'aria-pressed': String(!!pick.pressed(it)), onclick: () => pick.onPick(it) }, labelOf(it)) : el('span', { class: 'bar-label', text: labelOf(it) }));
  return el('ul', { class: 'bars' }, items.map((it) => el('li', { class: pick && pick.pressed(it) ? 'pressed' : null }, el('div', {},
    label(it), el('span', { class: 'bar-track' }, el('i', { style: `width:${(countOf(it) / max) * 100}%` })),
    el('span', { class: 'bar-count', text: int(countOf(it)) })))));
}
// A wider span than this means a bad year in the metadata: the chart then draws only the years
// present instead of hundreds of empty columns.
const MAX_FILLED_SPAN = 200;
const LABEL_GAP_PX = 4;
// Years before the first one holding at least this share of the peak share one leading column.
const EARLY_SHARE = 0.01;
/* The year to compare a paper's year against. A publication year is a calendar-year label with no
   timezone at all, so there is no zone it is "really" in and the reader's own is the wrong guess:
   reading the local year dated the boundary a day early for everyone west of UTC, which marked a
   legitimately next-year record as future-dated and counted recent papers from the year before.
   Read it in UTC instead, for one answer per instant for every reader. The reverse error is
   smaller but real: for the hours a reader east of UTC is already in the new year, their own
   calendar runs ahead of this one. Timestamps of a reader's own runs are the opposite case and
   stay local (about.js, research.js, ledger.js, knowledge.js, reviews.js). */
const utcYear = () => new Date(Date.now()).getUTCFullYear();
export const FUTURE_LEGEND = 'Lighter bar: dated in the future, check the record.';
/* Papers per year as a bar chart plus the same numbers in a 'Show as table' disclosure.
   - The years before the first year that holds at least 1% of the peak year's count share one
     leading column labelled '≤ YYYY' (YYYY: the last of them), when there are at least two of
     them; the table still lists every year.
   - The axis is linear after that: a year missing between two others gets a zero bar.
   - Labels: the first column, every year divisible by 5, the peak year and the last; once laid
     out, a middle label that would overlap its kept neighbour or the last label (by measured
     width) is hidden, except the peak year's, which hides the labels it would overlap. The peak
     and the last bar carry their count above them.
   - A year after the current one is drawn lighter (class 'future'), titled as a future-dated
     record, and FUTURE_LEGEND is printed under the chart.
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
  const all = present.map((year) => ({ year, count: given.get(year) }));
  const peakCount = Math.max(...all.map((r) => r.count));
  const firstFull = all.findIndex((r) => r.count >= peakCount * EARLY_SHARE);
  const early = firstFull >= 2 ? all.slice(0, firstFull) : [];
  const rest = all.slice(early.length);
  const first = rest[0].year;
  const last = rest[rest.length - 1].year;
  const span = last - first + 1;
  const list = span <= MAX_FILLED_SPAN ? Array.from({ length: span }, (_, i) => first + i) : rest.map((r) => r.year);
  const rows = list.map((year) => ({ year, count: given.get(year) || 0 }));
  const group = early.length ? { year: early[early.length - 1].year, count: early.reduce((s, r) => s + r.count, 0), group: true } : null;
  const cols = group ? [group, ...rows] : rows;
  const max = Math.max(1, ...cols.map((r) => r.count));
  const peak = rows.reduce((a, b) => (b.count > a.count ? b : a));
  const thisYear = utcYear();
  const labels = [];
  let peakLabel = null;
  const range = group ? `${int(group.count)} up to ${group.year}, then ${first}-${last}` : `${first}-${last}`;
  const chart = el('div', { class: 'years', role: 'img', 'aria-label': `Papers by year, ${range}, peak ${peak.year} with ${int(peak.count)}` },
    cols.map((r, i) => {
      const future = !r.group && r.year > thisYear;
      const isPeak = r === peak;
      const isLast = i === cols.length - 1;
      const kept = i === 0 || isLast || (!r.group && r.year % 5 === 0) || isPeak;
      const text = r.group ? `≤ ${r.year}` : String(r.year);
      const label = el('span', { class: 'year-label', text, style: kept ? null : 'visibility:hidden' });
      if (kept) labels.push(label);
      if (isPeak) peakLabel = label;
      const title = r.group ? `${r.year} and earlier: ${int(r.count)} papers`
        : `${r.year}: ${int(r.count)} papers` + (future ? '. Future-dated record: check metadata' : '');
      const pctH = (r.count / max) * 100;
      return el('div', { class: [future ? 'future' : '', r.group ? 'early' : '', isLast ? 'last' : ''].filter(Boolean).join(' ') || null, title },
        el('span', { class: 'year-bar' }, el('i', { class: future ? 'future' : null, style: `height:${pctH}%` }),
          (isPeak || isLast) && r.count > 0 ? el('b', { class: 'year-count', style: `bottom:${pctH}%`, text: int(r.count) }) : null),
        label);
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
  const hasFuture = cols.some((r) => !r.group && r.year > thisYear);
  const data = el('details', {}, el('summary', { text: 'Show as table' }),
    table([{ label: 'Year', render: (r) => String(r.year) + (r.year > thisYear ? ' (future-dated)' : '') },
      { label: 'Papers', num: true, render: (r) => int(r.count) }],
    (span <= MAX_FILLED_SPAN ? [...early, ...rows] : all).map((r) => ({ data: r })), 'Papers by year, as a table'));
  return el('div', { class: 'stack year-chart' }, chart, hasFuture ? el('p', { class: 'help year-legend', text: FUTURE_LEGEND }) : null, data);
}

/* A hit's text ends with '…' when the server cut it mid-sentence (no closing punctuation). */
const SENTENCE_END = /[.!?…:;)\]"'”’]\s*$/;
export const snippetText = (s) => { const t = String(s || '').trim(); return t && !SENTENCE_END.test(t) ? `${t}…` : t; };
const same = (a, b) => String(a || '').trim().toLowerCase().replace(/\s+/g, ' ') === String(b || '').trim().toLowerCase().replace(/\s+/g, ' ');
/* The raw retrieval score, as text for assistive technology and as the rank's title: it orders
   the results but is not a relevance judgement. /corpus/search runs no LLM relevance step
   (relevance is null), so no relevance figure is shown. */
const scoreText = (h) => (isNum(h.score) ? `retrieval score ${h.score.toFixed(3)}` : '');
/* Copies text to the clipboard; resolves true when it worked. Falls back to a hidden textarea and
   execCommand('copy') where the async clipboard is missing or refused. */
export async function copyText(text) {
  try {
    if (globalThis.navigator && navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch { /* fall back below */ }
  try {
    const area = el('textarea', { class: 'sr-only', 'aria-hidden': 'true', tabindex: -1 });
    area.value = text;
    document.body.append(area);
    area.select();
    const ok = typeof document.execCommand === 'function' && document.execCommand('copy');
    area.remove();
    return !!ok;
  } catch { return false; }
}
/* A key a reader can paste elsewhere: a DOI (10.<registrant>/<suffix>) or an arXiv id (2402.03300,
   quant-ph/0204101, with or without a version). The corpus's own key for a paper with neither
   ('ttl:' and a title hash) is not one. */
const DOI_KEY = /^10\.\d{4,9}\/\S+$/;
export const publicKey = (key) => { const k = String(key || '').trim(); return DOI_KEY.test(k) || ARXIV_ID.test(k); };
export const UNMATCHED_TAG = 'no query words';
export const UNMATCHED_TITLE = 'None of your query’s words occur in this paper’s title or passage; it is listed by embedding similarity only.';
/* A hit the server marked matched: false (no query word in its title or passage); an exact
   identifier hit never is one. */
export const unmatched = (h) => !!h && h.matched === false && !h.exact;
/* One search hit as a row of a divided list (li.hit): a muted rank number in the gutter (its title
   and a visually hidden line give the retrieval score), the title as h3 (a new-tab link when the
   url is an absolute http(s) address), one 'Authors · Year · Venue' line (the server sends the
   first three authors and 'et al.'), the identifier with a Copy button when it is a DOI or an
   arXiv id (publicKey), the passage clamped to three lines, and the categories (the server's
   category_labels, else the humanised ids).
   A hit without any of the query's words (unmatched) carries the class 'hit-unmatched' (a
   quieter title) and the square tag UNMATCHED_TAG in its meta line, titled UNMATCHED_TITLE.
   opts: rank (number; null with noRank leaves out the gutter: class 'no-rank'), noMark (no
   unmatched marking: the no-match list, whose heading already says so), onCategory({id,
   label}) makes each category a toggle button that sets the filter, activeId (the active filter,
   not repeated on the hit), announce(text) (a polite status for 'Copied'). An exact identifier
   hit has no score; it says how it was found. A titles-only record's passage is its title, so it
   is not printed twice. */
export function hitCard(h, opts = {}) {
  const cats = Array.isArray(h.categories) ? h.categories : [];
  const labels = Array.isArray(h.category_labels) ? h.category_labels : [];
  const title = plainTitle(h.title || h.key || 'Untitled');
  const authors = typeof h.authors === 'string' ? h.authors.trim() : (Array.isArray(h.authors) ? h.authors.filter(Boolean).join(', ') : '');
  const meta = [authors, h.year != null ? String(h.year) : '', h.venue ? String(h.venue) : ''].filter(Boolean);
  const score = scoreText(h);
  const rank = el('span', { class: 'hit-rank', title: score ? `Retrieval score ${h.score.toFixed(3)}` : null, 'aria-hidden': 'true',
    text: opts.rank != null && !h.exact ? String(opts.rank) : '' });
  let keyLine = null;
  if (h.key && publicKey(h.key)) {
    const copy = el('button', { type: 'button', class: 'link copy', 'aria-label': `Copy the identifier ${h.key}` }, 'Copy');
    copy.addEventListener('click', async () => {
      const ok = await copyText(String(h.key));
      copy.textContent = ok ? 'Copied' : 'Copy';
      if (typeof opts.announce === 'function') opts.announce(ok ? 'Copied' : 'Could not copy; select the identifier and copy it.');
      if (ok) setTimeout(() => { copy.textContent = 'Copy'; }, 2000);
    });
    keyLine = el('p', { class: 'hit-key' }, el('code', { text: String(h.key) }), ' ', copy);
  }
  const shownCats = cats.map((c, i) => ({ id: String(c), label: labels[i] ? fixAcronyms(labels[i]) : humanise(c) }))
    .filter((c) => c.id !== opts.activeId);
  const tag = (c) => (typeof opts.onCategory === 'function'
    ? el('button', { type: 'button', class: 'tag', 'aria-pressed': 'false', 'data-category': c.id, onclick: () => opts.onCategory(c) }, c.label)
    : el('span', { class: 'tag', text: c.label }));
  const off = !opts.noMark && unmatched(h);
  const cls = ['hit', off ? 'hit-unmatched' : '', opts.noRank ? 'no-rank' : ''].filter(Boolean).join(' ');
  return el('li', { class: cls, tabindex: -1 }, opts.noRank ? null : rank,
    el('div', { class: 'hit-body' },
      el('h3', {}, safeHref(h.url) ? extLink(safeHref(h.url), title) : title),
      meta.length || h.exact || off ? el('p', { class: 'meta hit-meta' }, h.exact ? chip('exact identifier match', 'chip-accent') : null,
        off ? el('span', { class: 'tag tag-unmatched', title: UNMATCHED_TITLE, text: UNMATCHED_TAG }) : null,
        meta.length ? el('span', { text: meta.join(' · ') }) : null) : null,
      keyLine,
      h.snippet && !same(h.snippet, h.title) ? el('p', { class: 'snippet clamp-3', text: snippetText(h.snippet) }) : null,
      shownCats.length ? el('div', { class: 'hit-tags' }, shownCats.map(tag)) : null,
      score ? el('span', { class: 'sr-only', text: ` ${score[0].toUpperCase()}${score.slice(1)}.` }) : null));
}
export const NO_MATCH = 'No matching papers.';
export const FILTER_SHORT = 'None of the papers that match this query best are in this category. Try a more specific query.';
export const SEARCH_MAX_K = 30;            // GET /corpus/search answers 422 above this
export const SEARCH_STEP = 10;             // the first page, and what 'Show 10 more' adds
export const SEARCH_HELP = 'Searches by keywords and by meaning. A DOI or arXiv id finds that exact paper.';
export const ORDER_HELP = 'Ordered by keyword and embedding match.';
/* The help line over a result list: how many hits hold a query word when some do not. */
export const matchHelp = (hits) => {
  const list = Array.isArray(hits) ? hits : [];
  const off = list.filter(unmatched).length;
  return off ? `${list.length - off} of ${list.length} contain your query words. The rest are nearest by embedding only.` : ORDER_HELP;
};
export const BROWSE_HELP = 'Newest first. Type a query to rank these by match.';
export const BROWSE_EMPTY = 'No papers in this category.';
/* The heading of a browse (no query): 'Newest 10 of 3,135 papers in <label>', or 'All 7 papers
   in <label>' / '1 paper in <label>' once every paper is shown. */
export const browseTitle = (shown, total, label) => {
  const where = label ? ` in ${label}` : ' in the corpus';
  if (shown < total) return `Newest ${int(shown)} of ${int(total)} papers${where}`;
  if (total === 1) return `1 paper${where}`;
  return total ? `All ${int(total)} papers${where}` : `0 papers${where}`;
};
export const TITLES_ONLY_HITS = 'This copy has titles only, so results show no passages.';
export const NEAREST_SHOWN = 3;
export const ECHO_STATUS_MAX = 80;
export const capText = (k) => `Showing the ${k} closest papers. Narrow the query or pick a category to see others.`;
/* The no-match sentence: no word of the query occurs in any retrieved paper (the server's
   no_match). */
export const noMatchText = (q) => `Nothing in the corpus matches “${q}”`;
const papers = (n) => `${n} ${n === 1 ? 'paper' : 'papers'}`;
/* The status line for a finished search, read out by the form's live region (and visually hidden,
   since the results heading says the same): 'Showing the N closest papers' (with ' in <category>'
   under a category filter), 'Found the paper with this identifier' for an exact identifier hit,
   the no-match sentence (the query cut to ECHO_STATUS_MAX characters) when the server found
   nothing that matches, or NO_MATCH for no hits. A browse ({ total }) reads 'Showing the newest
   10 of 3,135 papers in <category>' (browseTitle), or BROWSE_EMPTY. */
export const searchSummary = (count, noMatch = false, q = '', category = '', exact = false, browse = null) => {
  if (browse) return count ? `Showing ${browseTitle(count, browse.total, category).replace(/^Newest/, 'the newest').replace(/^All/, 'all')}` : BROWSE_EMPTY;
  if (noMatch) return `${noMatchText(clipText(q, ECHO_STATUS_MAX))}.`;
  if (exact) return 'Found the paper with this identifier';
  if (!count) return NO_MATCH;
  return (count === 1 ? 'Showing the closest paper' : `Showing the ${count} closest papers`) + (category ? ` in ${category}` : '');
};
/* The result of one search. r is the /corpus/search body ({query, browse, total, no_match,
   filter_exhausted, hits}); filter is the active category filter ({id, label}) or null. Each h2
   takes programmatic focus (tabindex -1), so a category change can move focus to the new
   results. Every branch's body is a .stack.
   opts: k (the number asked for), titlesOnly (the corpus has no abstracts), onMore() (the 'Show 10
   more' button, offered while k papers came back and k < SEARCH_MAX_K, or in a browse while
   fewer than total are shown), and onCategory / announce, passed to each hit.
   - A browse (r.browse: no query, a category): the h2 browseTitle (hits shown of r.total), the
     help line BROWSE_HELP (and TITLES_ONLY_HITS), the list without rank numbers, then 'Show N
     more' until every paper is shown; no hits: BROWSE_EMPTY.
   - An exact identifier hit first: the h2 'Paper with identifier “q”' and that paper alone; the
     other hits, if any, in a closed 'Other results' details element.
   - Hits: an h2 'Top N papers for “q”' when the full k came back, else 'N papers for “q”' (with
     ' in <category>' under a filter), the help line matchHelp (how many hits hold a query word,
     when some do not; else ORDER_HELP) and TITLES_ONLY_HITS on a titles-only corpus, the divided
     list, then 'Show 10 more' or, at the cap, capText.
   - No hits: the same h2 and the NO_MATCH box, or under a filter FILTER_SHORT.
   - no_match: the h2 is the no-match sentence; the first NEAREST_SHOWN of the hits, which are only
     the closest papers by meaning, are listed and the rest sit in a closed details element. */
const heading = (sec) => { const h = sec.querySelector('h2'); if (h) h.setAttribute('tabindex', '-1'); return sec; };
const hitList = (hits, opts, from = 0) => el('ol', { class: 'hit-list' },
  hits.map((h, i) => hitCard(h, { ...opts, rank: from + i + 1 })));
export function searchResults(r, q, filter, opts = {}) {
  const hits = Array.isArray(r.hits) ? r.hits : [];
  const query = typeof r.query === 'string' && r.query ? r.query : q;
  const scope = filter ? ` in ${filter.label}` : '';
  const k = Number(opts.k) || SEARCH_STEP;
  const hitOpts = { onCategory: opts.onCategory, announce: opts.announce, activeId: filter ? filter.id : null };
  const titlesNote = opts.titlesOnly ? el('p', { class: 'help', text: TITLES_ONLY_HITS }) : null;
  if (r.browse) {
    const total = Math.max(Number(r.total) || 0, hits.length);
    const label = filter ? filter.label : '';
    if (!hits.length) return heading(section(browseTitle(0, total, label), el('div', { class: 'stack' }, emptyBox(BROWSE_EMPTY))));
    const left = total - hits.length;
    const tail = left > 0 && typeof opts.onMore === 'function'
      ? el('button', { type: 'button', class: 'more-hits', onclick: opts.onMore }, `Show ${int(Math.min(SEARCH_STEP, left))} more`) : null;
    return heading(section(browseTitle(hits.length, total, label), el('div', { class: 'stack' },
      el('div', {}, el('p', { class: 'help', text: BROWSE_HELP }), titlesNote),
      el('ol', { class: 'hit-list' }, hits.map((h) => hitCard(h, { ...hitOpts, noRank: true }))), tail)));
  }
  if (r.no_match) {
    const shown = hits.slice(0, NEAREST_SHOWN);
    const more = hits.slice(NEAREST_SHOWN);
    const nearOpts = { ...hitOpts, noMark: true };   // the heading says none matches: no tag per hit
    return heading(section(noMatchText(query) + scope, el('div', { class: 'stack' },
      hits.length ? el('p', { class: 'help', text: 'Check the spelling or try fewer words. Closest papers by meaning:' }) : emptyBox(NO_MATCH),
      hits.length ? hitList(shown, nearOpts) : null,
      more.length ? el('details', { class: 'nearest' }, el('summary', { text: `Show ${more.length} more` }),
        hitList(more, nearOpts, NEAREST_SHOWN)) : null)));
  }
  if (hits.length && hits[0].exact) {
    const rest = hits.slice(1);
    return heading(section(`Paper with identifier “${query}”`, el('div', { class: 'stack' },
      el('ol', { class: 'hit-list' }, hitCard(hits[0], hitOpts)),
      rest.length ? el('details', { class: 'others' }, el('summary', { text: `Other results (${papers(rest.length)})` }),
        hitList(rest, hitOpts)) : null)));
  }
  if (!hits.length) return heading(section(`${papers(0)} for “${query}”${scope}`, el('div', { class: 'stack' }, emptyBox(filter ? FILTER_SHORT : NO_MATCH))));
  const full = hits.length >= k;
  const title = full && hits.length > 1 ? `Top ${hits.length} papers for “${query}”${scope}` : `${papers(hits.length)} for “${query}”${scope}`;
  let tail = null;
  if (full && k < SEARCH_MAX_K && typeof opts.onMore === 'function') {
    tail = el('button', { type: 'button', class: 'more-hits', onclick: opts.onMore }, `Show ${Math.min(SEARCH_STEP, SEARCH_MAX_K - k)} more`);
  } else if (full && k >= SEARCH_MAX_K) tail = el('p', { class: 'help', text: capText(hits.length) });
  // The h2 puts the results into heading navigation between the h1 and the hits' h3s.
  return heading(section(title, el('div', { class: 'stack' },
    el('div', {}, el('p', { class: 'help match-help', text: matchHelp(hits) }), titlesNote), hitList(hits, hitOpts), tail)));
}
/* Source ids as the collector writes them, with their usual names. */
export const SOURCE_NAMES = { arxiv: 'arXiv', pubmed: 'PubMed', openalex: 'OpenAlex', biorxiv: 'bioRxiv', medrxiv: 'medRxiv',
  curated: 'Curated list', chemrxiv: 'ChemRxiv', crossref: 'Crossref', semanticscholar: 'Semantic Scholar', unknown: 'Unknown' };
export const sourceName = (id) => (Object.hasOwn(SOURCE_NAMES, String(id).toLowerCase()) ? SOURCE_NAMES[String(id).toLowerCase()] : String(id));
export const TITLES_ONLY_ITEM = 'titles and metadata only (abstracts not included in this copy)';
export const titlesOnlyStats = (s) => Number(s && s.papers) > 0 && s.with_abstract === 0;
/* The papers dated from `year` on: the year after which the screen counts papers as recent is the
   one before the current year, summed from the payload's years; without years, the server's own
   recent_2025 count, labelled with its year. Returns { year, count } or null. */
export function recentCount(s) {
  const years = Array.isArray(s && s.years) ? s.years.filter((y) => y && Number.isInteger(Number(y.year))) : [];
  if (years.length) {
    const year = utcYear() - 1;
    return { year, count: years.reduce((n, y) => n + (Number(y.year) >= year ? Number(y.count) || 0 : 0), 0) };
  }
  return isNum(s && s.recent_2025) ? { year: 2025, count: s.recent_2025 } : null;
}
/* The corpus summary line: '<papers> papers · <n> with an abstract · <n> from <year> or later ·
   <passages> passages indexed', numbers in b; on a titles-only copy the second item is
   TITLES_ONLY_ITEM. An item the payload does not carry is left out. */
export function corpusSummary(s) {
  const item = (n, label) => el('span', {}, el('b', { text: int(n) }), ` ${label}`);
  const recent = recentCount(s);
  return [
    isNum(s.papers) ? item(s.papers, 'papers') : null,
    titlesOnlyStats(s) ? el('span', { text: TITLES_ONLY_ITEM }) : (isNum(s.with_abstract) ? item(s.with_abstract, 'with an abstract') : null),
    recent ? item(recent.count, `from ${recent.year} or later`) : null,
    isNum(s.chunks) ? item(s.chunks, 'passages indexed') : null,
  ].filter(Boolean);
}
export const CATEGORIES_SHOWN = 12;
export const STATS_WAITING = 'Corpus statistics will load when the server is back.';
export const STATS_INDEXING = 'Corpus statistics will load when the search index is ready.';
export const STATS_FAILED = 'Corpus statistics could not be loaded:';
export const CATEGORIES_HELP = 'Select a category to list its papers; add a query to search within it.';
/* The Library screen: the corpus summary line, the search form (query, category select and
   Search in one row; the active category filter as a removable chip under it), the results, and
   the corpus overview (categories, papers by year, sources), which folds into a closed boxed
   'Corpus overview' disclosure while results show.

   The category filter has three controls kept in step by setFilter(): the select, the category
   bars (toggle buttons) and the chip. Choosing a category re-runs the query in the field; with an
   empty field it lists the category's papers, newest first (a browse: /corpus/search without q),
   and Search with an empty field does the same while a category is chosen (with neither, the
   field says 'Enter a search query.'). A bar or a category on a hit moves focus to the new
   results' heading (the select leaves focus where it is; nothing focuses the query field, so a
   phone keyboard does not open); the chip's Remove button moves it to the query field, and with
   an empty field also clears a browse. A change while a search runs is sent when it ends.
   'Show 10 more' re-runs the last query with 10 more results (up to SEARCH_MAX_K), or in a browse
   fetches the next 10 by offset until every paper is shown, and focuses the first new hit. The
   screen keeps no search state in the address.

   The statistics load: while the server is unreachable ('api:unreachable' / 'api:reachable')
   the overview says STATS_WAITING and loads again when the server is back; during the index
   build (503) it says STATS_INDEXING and loads again on the next good 'health:update'; any other
   failure is an error box led by STATS_FAILED with a Try again button. */
export function renderLibrary(main) {
  const summary = el('p', { class: 'meta corpus-summary' });
  const overview = el('div', { class: 'library-overview' }, pendingText('Loading corpus statistics…'));
  const browse = el('details', { class: 'library-browse details-box' }, el('summary', { text: 'Corpus overview' }));
  const overviewSlot = el('div', { class: 'overview-slot' }, overview);
  const qInput = el('input', { type: 'search', name: 'q', id: 'library-q', required: true, enterkeyhint: 'search', autocomplete: 'off',
    placeholder: 'Search the corpus…', 'aria-describedby': 'library-help' });
  const catSelect = el('select', { name: 'category', id: 'library-category' }, el('option', { value: '', text: 'All categories' }));
  const submit = el('button', { type: 'submit', class: 'primary', text: 'Search' });
  const status = el('span', { class: 'search-status-text' });
  const statusLine = el('div', { class: 'search-status' }, status);
  const filterSlot = el('div', { class: 'row filter' });
  const results = el('div', { class: 'stack library-results' });
  const copied = el('span', { class: 'sr-only', 'aria-live': 'polite' });
  const form = el('form', { class: 'library-form', novalidate: true },
    el('div', { class: 'search-row' }, field('Query', qInput, 'grow field-q'), field('Category', catSelect, 'field-cat'),
      el('div', { class: 'form-actions' }, submit)),
    filterSlot, el('p', { class: 'help', id: 'library-help', text: SEARCH_HELP }), statusLine);
  let filter = null;                       // { id, label } of the active category filter
  let focusResults = false;                // a bar or hit category: focus the new results' heading
  let more = null;                         // a 'Show 10 more' request: { q, k, from } or, browsing, { browse, prev, from }
  let again = false;                       // a filter change arrived while a search was running
  let last = null;                         // the last result shown: { q, k } or { browse: true, hits }
  let stats = null;                        // the last /corpus/stats payload
  let catsExpanded = false;
  let down = false;                        // the server is unreachable (api.js events)
  let indexing = false;                    // the statistics call met the index build (503)
  const catLabel = (c) => (c.label ? fixAcronyms(c.label) : humanise(c.id));
  const titlesOnly = () => (stats ? titlesOnlyStats(stats) : !!(lastHealth() && lastHealth().corpus && lastHealth().corpus.titles_only));

  const collapse = (on) => {
    if (on && !browse.contains(overview)) { browse.open = false; browse.append(overview); overviewSlot.replaceChildren(browse); }
    else if (!on && overview.parentNode !== overviewSlot) overviewSlot.replaceChildren(overview);
  };
  const rerun = (moveFocus) => {
    if (form.dataset.busy) { again = true; return; }
    if (String(qInput.value || '').trim() || filter) { focusResults = moveFocus; form.requestSubmit(); }
    else if (last && last.browse) {          // the browse lost its category: nothing to list
      last = null;
      results.replaceChildren();
      collapse(false);
    }
  };
  const setFilter = (next) => {
    filter = next;
    filterSlot.replaceChildren(...(filter ? [el('span', { class: 'chip chip-accent' }, `Category: ${filter.label} `,
      el('button', { type: 'button', class: 'link', 'aria-label': `Remove the category filter ${filter.label}`, onclick: () => {
        setFilter(null);
        qInput.focus({ preventScroll: true });   // the button is gone: focus goes to the query, not <body>
        rerun(false);
      } }, 'Remove'))] : []));
    if (filter) clearFieldErrors(form);       // an empty query is no longer an error
    catSelect.value = filter ? filter.id : '';
    for (const b of overview.querySelectorAll('button[data-category]')) {
      const on = !!filter && b.getAttribute('data-category') === filter.id;
      b.setAttribute('aria-pressed', String(on));
      const li = b.closest('li');
      if (li) li.classList.toggle('pressed', on);
      if (on && li && li.hidden) expandCats(true);
    }
  };
  const pick = (c) => { setFilter(filter && filter.id === c.id ? null : c); rerun(true); };
  catSelect.addEventListener('change', () => {
    const id = catSelect.value;
    const opt = [...catSelect.options].find((o) => o.value === id);
    setFilter(id ? { id, label: (opt && opt.getAttribute('data-label')) || id } : null);
    rerun(false);
  });
  form.addEventListener('apierror', (e) => {
    if (qInput.getAttribute('aria-invalid') === 'true') return;   // shown under the field
    results.replaceChildren(errorBox(e.detail));
    collapse(false);
  });
  const announce = (text) => { copied.textContent = ''; setTimeout(() => { copied.textContent = text; }, 50); };
  wireForm(form, submit, status, async (fd, { signal }) => {
    const wantFocus = focusResults;
    const step = more;
    focusResults = false;
    more = null;
    again = false;
    status.classList.remove('sr-only');
    const active = filter;
    const browsing = step ? !!step.browse : (!String(fd.get('q') ?? '').trim() && !!active);
    const q = step ? (step.q || '') : (browsing ? '' : requiredText(fd, 'q', { empty: 'Enter a search query.' }, qInput));
    const k = step && !step.browse ? step.k : SEARCH_STEP;
    const cat = active ? `&category=${encodeURIComponent(active.id)}` : '';
    const path = browsing ? `/corpus/search?k=${k}${cat}${step ? `&offset=${step.from}` : ''}`
      : `/corpus/search?q=${encodeURIComponent(q)}&k=${k}${cat}`;
    let r;
    try {
      r = await api(path, undefined, { signal });
    } finally {
      if (again) setTimeout(() => rerun(false), 0);
    }
    if (browsing && step) r = { ...r, hits: [...step.prev, ...(Array.isArray(r.hits) ? r.hits : [])] };
    const hits = Array.isArray(r.hits) ? r.hits : [];
    last = browsing ? { browse: true, hits } : { q, k };
    results.replaceChildren(searchResults(r, q, active, { k, titlesOnly: titlesOnly(), announce,
      onCategory: (c) => { setFilter(c); rerun(true); },
      onMore: () => {
        if (!last || form.dataset.busy) return;
        more = last.browse ? { browse: true, prev: last.hits, from: last.hits.length }
          : { q: last.q, k: Math.min(SEARCH_MAX_K, last.k + SEARCH_STEP), from: last.k };
        form.requestSubmit();
      } }));
    collapse(hits.length > 0);
    if (step) {
      const first = results.querySelectorAll('li.hit')[step.from];
      if (first) (first.querySelector('h3 a') || first).focus({ preventScroll: false });
    } else if (wantFocus) {
      const h = results.querySelector('h2');
      if (h) { h.scrollIntoView({ block: 'start', behavior: prefersReducedMotion() ? 'auto' : 'smooth' }); h.focus({ preventScroll: true }); }
    }
    status.classList.add('sr-only');        // the results heading says the same on screen
    return searchSummary(hits.length, !!r.no_match, typeof r.query === 'string' && r.query ? r.query : q, active ? active.label : '',
      !!(hits[0] && hits[0].exact), browsing ? { total: Math.max(Number(r.total) || 0, hits.length) } : null);
  }, { result: results });
  main.append(screenHead('Library', 'The papers on this server. Answers and hypotheses cite only these.'), summary, form, results, overviewSlot, copied);

  // ---- the overview ----
  let catList = null;
  let catToggle = null;
  function expandCats(on) {
    catsExpanded = on;
    if (!catList) return;
    [...catList.children].forEach((li, i) => { li.hidden = !on && i >= CATEGORIES_SHOWN; });
    if (catToggle) {
      catToggle.setAttribute('aria-expanded', String(on));
      catToggle.textContent = on ? 'Show fewer categories' : `Show all ${catList.children.length} categories`;
    }
  }
  const drawStats = (s) => {
    stats = s;
    summary.replaceChildren(...corpusSummary(s));
    const cats = (Array.isArray(s.categories) ? s.categories : []).slice().sort((a, b) => (b.count || 0) - (a.count || 0));
    const sources = Array.isArray(s.sources) ? s.sources : [];
    catSelect.replaceChildren(el('option', { value: '', text: 'All categories' }),
      ...cats.map((c) => el('option', { value: String(c.id), 'data-label': catLabel(c), text: `${catLabel(c)} (${int(c.count || 0)})` })));
    catSelect.value = filter ? filter.id : '';
    catList = cats.length ? barList(cats, catLabel, (c) => c.count || 0, { idOf: (c) => String(c.id), pressed: (c) => !!filter && filter.id === String(c.id),
      onPick: (c) => pick({ id: String(c.id), label: catLabel(c) }) }) : null;
    catToggle = cats.length > CATEGORIES_SHOWN ? el('button', { type: 'button', class: 'link cat-toggle', 'aria-expanded': 'false',
      onclick: () => expandCats(!catsExpanded) }) : null;
    const pressedAt = cats.findIndex((c) => filter && filter.id === String(c.id));
    expandCats(catsExpanded || pressedAt >= CATEGORIES_SHOWN);
    overview.replaceChildren(
      el('div', { class: 'overview-main' }, section('Categories', cats.length ? [el('p', { class: 'help', text: CATEGORIES_HELP }),
        catList, catToggle] : emptyBox('No categories.'))),
      el('div', { class: 'overview-side' }, section('Papers by year', yearChart(Array.isArray(s.years) ? s.years : [])),
        // replaceChildren would print a null as the text 'null': the Sources section is left out instead.
        sources.length ? section('Sources', barList(sources, (x) => sourceName(x.source), (x) => x.count || 0)) : null));
  };
  const waiting = () => overview.replaceChildren(emptyBox(STATS_WAITING));
  const refresh = () => {
    if (down && !stats) { waiting(); return Promise.resolve(); }
    return api('/corpus/stats').then(drawStats).catch((err) => {
      if (stats) return;                          // keep the overview already drawn
      if (down || err.status === 0) { waiting(); return; }
      if (err.status === 503) { indexing = true; overview.replaceChildren(emptyBox(STATS_INDEXING)); return; }
      overview.replaceChildren(el('div', { class: 'error', role: 'alert' }, el('b', { text: STATS_FAILED }), ' ', err.message, ' ',
        el('button', { type: 'button', class: 'link', onclick: () => { overview.replaceChildren(pendingText('Loading corpus statistics…')); refresh(); } }, 'Try again')));
    });
  };
  // A 503 while the index is built: load again once /health reports the server ready.
  document.addEventListener('health:update', (e) => { if (indexing && e.detail && !stats) { indexing = false; refresh(); } });
  document.addEventListener('api:unreachable', () => { down = true; if (!stats && !overview.querySelector('.error')) waiting(); });
  document.addEventListener('api:reachable', () => {
    const was = down;
    down = false;
    if (was && !stats && main.isConnected) refresh();
  });
  return { focus: qInput, refresh };
}
