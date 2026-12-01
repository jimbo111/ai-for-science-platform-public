/* Ask screen: a cited answer with its trust panel and sources.

   The result is headed by an eyebrow naming its type ('Answer', 'Quoted passages' or 'Matching
   titles') inside an h2 that echoes the question. When no language model wrote the answer (the
   server's `writer` is 'extractive-stub'):
   - on a corpus with abstracts the quoted sentences are grouped by the source they are copied
     from (one section.quote-group per cited marker, its sentences in a blockquote);
   - when every cited passage is just its paper's title (the public, titles-only copy; listMode)
     the answer is one ordered list 'Papers whose titles match', each item being the source
     itself (id src-P<n>), and no separate 'Cited in the answer' list is drawn; the trust panel
     then says there is nothing to check (no grounding line) and the status line counts matching
     titles;
   - the trust panel leads with the best match (the share of the question's words found in the
     best passage), since 100% grounding is automatic for copied text; it is stated once as a meta
     line, and the standing no-model notes sit in a closed 'How this was checked' disclosure.
   A model-written answer keeps paragraphs with marker buttons and a panel led by grounding.
   A refusal (claims 0) is one full-width block ('No answer from these papers') with next steps,
   then the nearest matches that share a word with the question, numbered 1..n in plain rank
   labels (they are not cited, so they do not take the marker style).
   On narrow screens (1100 px and below) the panel follows the answer, and a one-line summary under
   the heading (p.trust-line) leads to it.
   While /health reports no language model (privacy.llm 'stub') the demo-mode notice sits at the
   top of the screen (with a titles-only sentence when /health corpus.titles_only is true), and
   on a titles-only corpus the page description says Ask finds matching titles (ASK_BLURB_TITLES).
   On a phone (760 px and below) the form comes before the notice and the examples
   (phoneFormFirst).
   While a question is pending and the result area is empty (no earlier answer kept on screen as
   stale), a placeholder with the result's footprint holds the ask-grounding animation (48 px,
   aria-hidden) from GROUNDING_DELAY_MS on; it is removed when the request settles, either way,
   before the answer or the error is shown. The 'Working…' text in the form row carries the
   message. */
import { safeHref, el, extLink, isNum, pct, rel10, emptyBox, screenHead, section, numberInput, demoModeNotice, animHosts, plainTitle, prefersReducedMotion, EXTRACTIVE_STUB } from './dom.js';
import { api, UNREACHABLE } from './api.js';
import { lastHealth, degradedMessage } from './health.js';
import { wireForm, submitOnEnter, wholeNumber, requiredText, lengthCounter, revealResult, clipText, ECHO_MAX, ENTER_HINT } from './forms.js';
import { mountAnim } from './anim.js';

// ---------- Ask ----------
export { EXTRACTIVE_STUB };
export const WORD_OVERLAP = 'word-overlap';
const isExtractive = (a) => a.writer === EXTRACTIVE_STUB;
const groundingOf = (a) => (isNum(a.grounding) ? a.grounding : a.confidence);
/* A relevance number with what it measures: 'word overlap 5.0/10' when the server scored it as the
   share of the question's content words found in the passage (relevance_method 'word-overlap'),
   else 'relevance 5.0/10'. */
export const measureName = (method) => (method === WORD_OVERLAP ? 'word overlap' : 'relevance');
export const relevanceLabel = (x, method) => `${measureName(method)} ${rel10(x)}`;
/* True when the grounding figure says nothing: every sentence was copied from its passage, so it
   matches by construction (extractive writer, grounding 1, at least one claim). */
export const automaticGrounding = (a) => isExtractive(a) && a.claims !== 0 && groundingOf(a) === 1;
/* The best match leads the panel only when it is a number (a payload without top_relevance keeps
   grounding first). */
const leadsWithMatch = (a) => automaticGrounding(a) && isNum(a.top_relevance);
/* List mode: an extractive answer (not a refusal) whose every cited passage is just its paper's
   title, as on the titles-only copy. The answer is then a list of matching titles. */
export function listMode(a) {
  const sources = Array.isArray(a.sources) ? a.sources : [];
  const cited = sources.filter((s) => s.cited !== false);
  return isExtractive(a) && a.claims !== 0 && cited.length > 0 && cited.every(passageIsTitle);
}

function reveal(node) {
  node.scrollIntoView({ block: 'center', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
  node.focus({ preventScroll: true });
}
export function jumpTo(id) {
  const node = document.getElementById(id);
  if (!node) return;
  reveal(node);
  node.classList.add('flash');
  setTimeout(() => node.classList.remove('flash'), 1200);
}
/* The marker button that last led to each source ('P1' -> button), for that source's 'Back to
   sentence' button. */
const lastMarker = new Map();
/* From a marker in the answer to its source: opens the source's passage, shows its 'Back to
   sentence' button and moves focus to the source. */
export function goToSource(marker, from) {
  const item = document.getElementById('src-' + marker);
  if (!item) return;
  if (from) lastMarker.set(marker, from);
  const passage = item.querySelector('details.passage');
  if (passage) passage.open = true;
  const back = item.querySelector('button.back');
  if (back && from) back.hidden = false;
  jumpTo('src-' + marker);
}
function backToSentence(marker) {
  const from = lastMarker.get(marker);
  if (from && from.isConnected) reveal(from);
}
/* Citation markers, as the server's parser reads them (models/verifier.py CITE_MARK and
   knowledge/citations.py): [P1], [P1-P3], [P1, P3], [P1 and P2], [P1][P2] and parenthesised (P2).
   A range expands inclusively (at most 50 wide, else its two ends); a parenthesised group counts
   only when every number in it is a known source, so prose such as "(P53)" stays text. */
const SEP = '(?:,|;|/|&|and|-|–|—|to)';
const MARK_BODY = `\\s*P\\s*\\d+(?:\\s*(?:${SEP}\\s*(?:P\\s*)?\\d+|P\\s*\\d+))*\\s*(?:[,;&]\\s*)?`;
const CITE_MARK = new RegExp(`\\[${MARK_BODY}\\]|\\(${MARK_BODY}\\)`, 'gi');
export function markerNumbers(group) {
  const seen = new Set();
  for (const m of String(group).matchAll(/(\d+)\s*(?:-|–|—|to)\s*P?\s*(\d+)|(\d+)/gi)) {
    if (m[3] !== undefined) { seen.add(Number(m[3])); continue; }
    const [lo, hi] = [Number(m[1]), Number(m[2])].sort((a, b) => a - b);
    if (hi - lo <= 50) for (let x = lo; x <= hi; x += 1) seen.add(x);
    else { seen.add(lo); seen.add(hi); }
  }
  return [...seen];
}
/* The citation markers in `text` that name a known source, as { index, end, markers, punct }:
   `markers` the known and unknown names in the group ('P1', ...), `punct` the punctuation right
   after the marker ('' when none). Prose such as "(P53)" and markers with no known source are
   skipped. */
function citations(text, known) {
  const found = [];
  for (const m of String(text).matchAll(CITE_MARK)) {
    const group = m[0];
    const markers = markerNumbers(group).map((x) => 'P' + x);
    const paren = group.startsWith('(');
    if (!markers.length || (paren && !markers.every((mk) => known.has(mk)))) continue;   // prose, not a citation
    if (!markers.some((mk) => known.has(mk))) continue;          // e.g. [P9] with no P9: stays text
    const end = m.index + group.length;
    const punct = (/^[.,;:]/.exec(String(text).slice(end)) || [''])[0];
    found.push({ index: m.index, end, markers, punct });
  }
  return found;
}
/* A marker button, kept on one line with punctuation that directly follows it (the span .cite). */
function markerButton(marker) {
  const b = el('button', { type: 'button', class: 'marker', 'aria-label': 'Go to source ' + marker }, marker);
  b.addEventListener('click', () => goToSource(marker, b));
  return b;
}
/* The answer text with one button per cited source that exists, in place of the marker ([P1-P3]
   gives P1, P2 and P3, separated by spaces). A marker none of whose numbers is a source stays as
   written; in a group that mixes them, a number without a source stays as plain text. */
function citedLine(node, para, known) {
  let last = 0;
  for (const c of citations(para, known)) {
    node.append(para.slice(last, c.index));
    const cite = el('span', { class: 'cite' });
    c.markers.forEach((mk, i) => {
      if (i) cite.append(' ');
      cite.append(known.has(mk) ? markerButton(mk) : mk);
    });
    if (c.punct) cite.append(c.punct);
    node.append(cite);
    last = c.end + c.punct.length;
  }
  node.append(para.slice(last));
  return node;
}
const norm = (t) => String(t || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
/* True when a source's passage is only its paper's title (a titles-only corpus). */
export const passageIsTitle = (s) => Boolean(s && s.title && s.passage) && norm(s.passage) === norm(s.title);
/* A leading 'Abstract' / 'Abstract:' that the metadata carries before the abstract text, removed
   for display only. */
export const stripAbstract = (t) => String(t == null ? '' : t).replace(/^\s*abstract\b\s*[:.–—-]?\s*/i, '');
/* The quoted sentences of an extractive answer, in answer order, as { marker, text }: `marker` is
   the first known source the sentence cites and `text` the sentence without its marker (with the
   punctuation that followed the marker). Null when some text is not followed by a known marker
   (the answer is then shown as written). */
export function quotedSentences(text, known) {
  const s = String(text || '');
  const out = [];
  let last = 0;
  for (const c of citations(s, known)) {
    const body = s.slice(last, c.index).trim();
    last = c.end + c.punct.length;
    if (!body) continue;
    const marker = c.markers.find((mk) => known.has(mk));
    const tail = /[.!?…]["'”’)\]]?$/.test(body) ? '' : (c.punct === ',' || c.punct === ';' || c.punct === ':' ? '.' : c.punct || '.');
    out.push({ marker, text: body + tail, bare: body });
  }
  if (s.slice(last).trim()) return null;
  return out.length ? out : null;
}
/* A source's title as plain text, and its year and identifier ('2024', '10.1038/x'); the
   identifier comes from the citation's trailing '[...]'. */
const titleOf = (s) => plainTitle(s.title || s.citation || s.url || '') || '—';
const idOf = (s) => {
  const m = /\[([^\]]+)\]\s*$/.exec(String(s.citation || ''));
  return m ? m[1] : '';
};
const yearOf = (s) => (s.year != null && s.year !== '' ? String(s.year) : '');
/* The source's title as a new-tab link (absolute http(s) url only), else plain text. */
const titleLink = (s, text = titleOf(s)) => (safeHref(s.url) ? extLink(safeHref(s.url), text, { class: 'src-title' }) : el('span', { class: 'src-title', text }));
/* A P-number label in the marker's style, for a source that is itself the target (not a button). */
const markerLabel = (marker) => el('code', { class: 'pnum', text: marker });

/* A muted line of parts joined by ' · '; each part but an identifier stays on one line. */
function metaLine(cls, parts) {
  const items = parts.filter(Boolean);
  if (!items.length) return null;
  return el('div', { class: cls }, items.flatMap((t, i) => [i ? ' · ' : null, el('span', { text: t })]));
}
/* The title-only answer: one ordered list of the cited papers, each item the source itself
   (id src-P<n>, focusable), with its title as the link and a muted line 'year · id · word overlap
   8.3/10'. */
function titleMatches(cited, method) {
  return el('div', { class: 'answer answer-titles' },
    el('h3', { class: 'answer-sub', text: 'Papers whose titles match' }),
    el('ol', { class: 'title-matches' }, cited.map((s) => el('li', { id: 'src-' + s.marker, tabindex: -1 },
      markerLabel(s.marker),
      el('div', { class: 'tm-body' }, titleLink(s),
        metaLine('tm-meta', [yearOf(s), idOf(s), isNum(s.relevance) ? relevanceLabel(s.relevance, method) : '']))))));
}
/* The quoted answer with abstracts: one section per cited source, in the order the answer first
   cites it, headed by the marker button, a short title and the year, its sentences in a
   blockquote. */
function quoteGroups(sentences, sources) {
  const byMarker = new Map(sources.map((s) => [s.marker, s]));
  const groups = new Map();
  for (const q of sentences) {
    if (!groups.has(q.marker)) groups.set(q.marker, []);
    groups.get(q.marker).push(stripAbstract(q.text));
  }
  return el('div', { class: 'answer answer-quotes' }, [...groups].map(([marker, list]) => {
    const s = byMarker.get(marker) || {};
    return el('section', { class: 'quote-group' },
      el('div', { class: 'quote-head' }, markerButton(marker),
        el('span', { class: 'qh-title', text: clipText(titleOf(s), 90) }),
        yearOf(s) ? el('span', { class: 'qh-year', text: yearOf(s) }) : null),
      el('blockquote', { text: list.join(' ') }));
  }));
}
/* The answer body. With `asList` (every cited source's passage is its title) it is the list of
   matching titles; with `quotes` (an extractive answer) the sentences grouped per source; else
   paragraphs with marker buttons. */
export function answerBlock(text, sources, { asList = false, quotes = false, method = '' } = {}) {
  const known = new Set(sources.map((s) => s.marker));
  if (asList) return titleMatches(sources.filter((s) => s.cited !== false), method);
  if (quotes) {
    const sentences = quotedSentences(text, known);
    if (sentences) return quoteGroups(sentences, sources);
  }
  const wrap = el('div', { class: 'answer' });
  for (const para of String(text || '').split(/\n{2,}/)) wrap.append(citedLine(el('p'), para, known));
  return wrap;
}
export const EXTRACTIVE_NOTE = 'These sentences are copied from the retrieved passages. No model read or combined them, so 100% grounding is automatic here.';
export const STUB_VERIFIER_NOTE = 'Grounding here compares words, not meaning. Set AISCI_VERIFY=llm on the server for a meaning-based check.';
export const OFF_TOPIC_TITLE = 'Possibly off-topic';
export const OFF_TOPIC_NOTE = 'The best passage contains fewer than 70% of the content words in your question. The passages may be about something else.';
export const WORD_OVERLAP_NOTE = "Share of your question's content words found in the best passage, not topical relevance.";
export const GROUNDING_EXPLAIN = 'Share of sentences that match their cited passage. This measures faithfulness to the sources, not whether the answer is correct or useful.';
export const BEST_MATCH_LABEL = 'Best match: share of question words found';
export const AUTOMATIC_GROUNDING = 'Grounding: 100% (automatic for copied text)';
export const BEST_TITLE_LABEL = 'Best title match: share of question words found';
export const NOTHING_TO_CHECK = 'Nothing to check: this is a list of titles, not an answer.';
/* Notes that hold for every answer while no model is connected, as [kind, title, body]: shown in
   the trust panel's closed 'How this was checked' disclosure, and not counted as warnings. */
export function trustNotes(a) {
  const declined = a.claims === 0;
  const notes = [];
  if (isExtractive(a) && !declined) notes.push(['note', 'Copied text, not a written answer', EXTRACTIVE_NOTE]);
  if (a.verifier === 'stub' && !declined) notes.push(['note', 'Checked by word matching only', STUB_VERIFIER_NOTE]);
  return notes;
}
/* The trust panel's warnings as [kind, title, body] (about this answer); counted in the Ask status
   summary. */
export function trustWarnings(a) {
  const declined = a.claims === 0;
  const warnings = [];
  if (a.degraded) warnings.push(['danger', 'Ran degraded', degradedMessage(lastHealth())]);
  if (a.relevance_unverified) warnings.push(['warn', 'Relevance not verified', 'The system could not confirm the retrieved passages are about this question.']);
  if (a.relevance_weak && !declined) warnings.push(['warn', OFF_TOPIC_TITLE, OFF_TOPIC_NOTE]);
  if (a.relevance_marginal) warnings.push(['warn', 'Marginally on-topic', `Best passage ${relevanceLabel(a.top_relevance, a.relevance_method)}. The corpus may not cover this question; the answer may be padding.`]);
  const unv = Array.isArray(a.unverified) ? a.unverified : [];
  if (unv.length) {
    warnings.push(['danger', `${unv.length} claim${unv.length === 1 ? '' : 's'} not verified against sources`,
      el('ul', {}, unv.map((c) => el('li', { text: c })))]);
  }
  return warnings;
}
const warningBox = ([kind, title, body]) => el('div', { class: `warning ${kind}` }, el('b', { text: title }), body);
/* The best passage's relevance as a meta row, labelled with what it measures. Null when nothing
   was retrieved (no number to show). */
function topRelevance(a) {
  if (!isNum(a.top_relevance)) return null;
  const overlap = a.relevance_method === WORD_OVERLAP;
  return el('div', { class: 'meta top-relevance' },
    el('span', {}, 'Top relevance: ', el('b', { text: overlap ? `word overlap ${rel10(a.top_relevance)}` : rel10(a.top_relevance) })));
}
/* The closed 'How this was checked' disclosure: the standing notes (not for a list of titles,
   where nothing was checked), and what the word-overlap number measures. Null when there is
   nothing to say. */
function howChecked(a, extra = []) {
  const items = [...extra, ...(listMode(a) ? [] : trustNotes(a).map(([, title, body]) => [title, body]))];
  if (a.relevance_method === WORD_OVERLAP && isNum(a.top_relevance)) items.push(['Word overlap', WORD_OVERLAP_NOTE]);
  if (!items.length) return null;
  return el('details', { class: 'how-checked' }, el('summary', { text: 'How this was checked' }),
    el('div', { class: 'stack-tight' }, items.map(([title, body]) => el('p', {}, el('b', { text: title }), ' ', body))));
}
/* a.claims is the number of checkable claims (/ask); a payload without the field (an older
   server) is treated as having claims. 0 means the system declined to answer: the panel is then
   the refusal block. When grounding is automatic (copied text) the big figure is the best match
   and grounding is one meta line; for a list of titles (listMode) the figure is the best title
   match and the meta line says there is nothing to check; otherwise grounding leads. Warnings
   come right under the big figure; the standing notes are in a closed disclosure and are not
   counted as warnings. */
export const verifierText = (v) => (v === 'stub' ? 'word matching (stub)' : (v || 'unknown'));
export const TRUST_PANEL_ID = 'trust-panel';
export function trustPanel(a) {
  if (a.claims === 0) return refusalBlock(a);
  const stub = a.verifier === 'stub';
  const warningNodes = trustWarnings(a).map(warningBox);
  const verifier = el('div', { class: 'meta' }, el('span', {}, 'Verifier: ', el('b', { text: verifierText(a.verifier) })));
  const panel = (...kids) => el('aside', { class: 'card trust', id: TRUST_PANEL_ID, tabindex: -1, 'aria-label': 'Trust panel' }, ...kids);
  const bar = (share, neutral) => el('div', { class: `bar ${neutral ? 'bar-neutral' : ''}`, 'aria-hidden': 'true' },
    el('span', { style: `width:${Math.max(0, Math.min(1, share || 0)) * 100}%` }));
  if (leadsWithMatch(a)) {
    const overlap = a.relevance_method === WORD_OVERLAP;
    const list = listMode(a);
    const label = list ? BEST_TITLE_LABEL : (overlap ? BEST_MATCH_LABEL : 'Best match: relevance of the best passage');
    return panel(
      el('div', { class: 'big-label', text: label }),
      el('div', { class: 'big', text: rel10(a.top_relevance) }),
      bar(a.top_relevance / 10, true),
      warningNodes.length ? el('div', { class: 'warnings' }, warningNodes) : el('p', { class: 'muted no-warnings', text: 'No warnings raised.' }),
      list ? el('div', { class: 'trust-meta' }, el('div', { class: 'meta nothing-to-check', text: NOTHING_TO_CHECK }))
        : el('div', { class: 'trust-meta' }, el('div', { class: 'meta', text: AUTOMATIC_GROUNDING }), verifier),
      howChecked(a));
  }
  const g = groundingOf(a);
  return panel(
    el('div', { class: 'big-label', text: 'Grounding' }),
    el('div', { class: 'big', text: pct(g) }),
    bar(g, stub),
    warningNodes.length ? el('div', { class: 'warnings' }, warningNodes)
      : el('div', { class: 'warnings' }, el('div', { class: 'warning calm' }, el('b', { text: 'No warnings raised' }), 'Every claim matched a cited passage.')),
    el('p', { class: 'muted explain', text: GROUNDING_EXPLAIN }),
    el('div', { class: 'trust-meta' }, verifier, topRelevance(a)),
    howChecked(a));
}
/* The one-line summary under the result heading on narrow screens (hidden above 1100 px, where
   the panel sits beside the answer): 'Best match 8.3/10 · word matching · 1 warning' ('Best title
   match 8.3/10 · 1 warning' for a list of titles, where nothing was checked), a button that
   scrolls to the panel and focuses it. */
export function trustLine(a) {
  const n = trustWarnings(a).length;
  const list = listMode(a) && leadsWithMatch(a);
  const lead = list ? `Best title match ${rel10(a.top_relevance)}`
    : (leadsWithMatch(a) ? `Best match ${rel10(a.top_relevance)}` : `Grounding ${pct(groundingOf(a))}`);
  const how = list ? '' : `${a.verifier === 'stub' ? 'word matching' : verifierText(a.verifier)} · `;
  const go = el('button', { type: 'button', class: 'link', 'aria-controls': TRUST_PANEL_ID },
    `${lead} · ${how}`, el('span', { class: n ? 'warn-count' : null, text: plural(n, 'warning', 'warnings') }));
  go.addEventListener('click', () => {
    const p = document.getElementById(TRUST_PANEL_ID);
    if (p) reveal(p);
  });
  return el('p', { class: 'trust-line' }, go);
}
/* One source: its P-number, title (a link when the url is absolute http(s)) with year and
   identifier on a muted line, its relevance number (what it measures is named once on the list's
   heading row, and in a visually hidden prefix), and, when the server sent the passage, a closed
   details element holding it ('Show cited passage', or 'Show retrieved passage' for a source the
   answer does not cite; 'Hide …' while open) with a 'Back to sentence' button that stays hidden
   until a marker in the answer leads here. Sentences of the answer quoted from this passage are
   marked in it. */
export const CUT_NOTE = 'Passage cut at the retrieval window. Open the paper for the full abstract.';
function markedPassage(text, quoted) {
  const ranges = [];
  for (const q of quoted || []) {
    const needle = stripAbstract(q).trim();
    if (needle.length < 8) continue;
    const at = text.indexOf(needle);
    if (at < 0) continue;
    let end = at + needle.length;
    if (/[.!?]/.test(text[end] || '')) end += 1;
    ranges.push([at, end]);
  }
  ranges.sort((x, y) => x[0] - y[0]);
  const quote = el('blockquote');
  let last = 0;
  for (const [a, b] of ranges) {
    if (a < last) continue;                 // overlaps the previous mark
    quote.append(text.slice(last, a), el('mark', { text: text.slice(a, b) }));
    last = b;
  }
  quote.append(text.slice(last));
  return quote;
}
/* `rank`: a source listed only as a near match (a refusal) shows its plain rank (1..n) in place of
   its marker, in the quiet .marker-plain style: it is not cited, so it takes no marker look. */
function sourceItem(s, method, quoted, rank = 0) {
  const raw = typeof s.passage === 'string' && s.passage.trim() && !passageIsTitle(s) ? stripAbstract(s.passage).trim() : '';
  const cut = raw && !/[.!?]["'”’)\]]?$/.test(raw);
  const back = el('button', { type: 'button', class: 'link back', hidden: true, text: 'Back to sentence' });
  back.addEventListener('click', () => backToSentence(s.marker));
  const verb = s.cited === false ? 'retrieved' : 'cited';
  const summary = el('summary', { text: `Show ${verb} passage` });
  const meta = metaLine('src-meta', [yearOf(s), s.title ? idOf(s) : '']);
  const passage = raw ? el('details', { class: 'passage' }, summary,
    markedPassage(cut ? raw + ' …' : raw, quoted), cut ? el('p', { class: 'cut-note', text: CUT_NOTE }) : null, back) : null;
  if (passage) passage.addEventListener('toggle', () => { summary.textContent = `${passage.open ? 'Hide' : 'Show'} ${verb} passage`; });
  return el('li', { id: 'src-' + s.marker, tabindex: -1 },
    rank ? el('span', { class: 'marker-plain', text: String(rank) }) : markerLabel(s.marker),
    el('div', { class: 'src-cite' }, titleLink(s), meta),
    el('span', { class: 'rel' }, el('span', { class: 'sr-only', text: measureName(method) + ' ' }), rel10(s.relevance)),
    passage);
}
/* Sources split by the server's per-source `cited` flag: the ones the answer cites, and the ones
   retrieved but not cited (they support nothing in the answer). When nothing is cited (a refusal)
   the passages are the nearest matches, not evidence. A payload without `cited` lists every
   source as cited. Each group is its own <ol>, headed by an h3 with the measure named as a caption
   ('word overlap' or 'relevance'). `method` is the response's relevance_method. `opts.answer` is
   the answer text (its quoted sentences are marked in the passages); `opts.skipCited` leaves the
   cited group out (the title-only answer already lists those sources). */
export const NO_SHARED_WORD = 'No passage shares a word with the question.';
export const nearMatches = (sources) => sources.filter((s) => s.cited === false && !(isNum(s.relevance) && s.relevance <= 0));
export function sourcesList(sources, method, { answer = '', skipCited = false } = {}) {
  if (!sources.length) return emptyBox('No sources were retrieved.');
  const cited = sources.filter((s) => s.cited !== false);
  const other = sources.filter((s) => s.cited === false);
  const known = new Set(sources.map((s) => s.marker));
  const quotedBy = new Map();
  for (const q of quotedSentences(answer, known) || []) {
    if (!quotedBy.has(q.marker)) quotedBy.set(q.marker, []);
    quotedBy.get(q.marker).push(q.bare);
  }
  const group = (title, list, ranked = false) => el('div', { class: 'source-group' },
    el('div', { class: 'sources-head' }, el('h3', { text: title }), el('span', { class: 'caption', 'aria-hidden': 'true', text: measureName(method) })),
    el('ol', { class: 'sources' }, list.map((s, i) => sourceItem(s, method, quotedBy.get(s.marker), ranked ? i + 1 : 0))));
  if (!cited.length) {
    // a refusal: a passage with no word of the question in it is not a near match
    const near = nearMatches(sources);
    return near.length ? group('Nearest matches, not used as evidence', near, true) : emptyBox(NO_SHARED_WORD);
  }
  if (skipCited) return other.length ? group('Also retrieved (not cited)', other) : null;
  return el('div', { class: 'stack' }, group('Cited in the answer', cited), other.length ? group('Also retrieved (not cited)', other) : null);
}
/* A refusal (claims 0): one full-width block with the server's sentence, how close the best
   passage came, next steps and the verifier, plus any warnings about the run. */
export const REFUSAL_HEADING = 'No answer from these papers';
export function refusalBlock(a) {
  const overlap = a.relevance_method === WORD_OVERLAP;
  const best = isNum(a.top_relevance)
    ? (overlap ? `Best match shares ${rel10(a.top_relevance)} of your question's words.` : `Best match relevance ${rel10(a.top_relevance)}.`) : '';
  const warnings = trustWarnings(a).map(warningBox);
  return el('div', { class: 'refusal', role: 'region', 'aria-label': REFUSAL_HEADING },
    el('h3', { text: REFUSAL_HEADING }),
    a.answer ? el('p', { text: String(a.answer) }) : null,
    best ? el('p', { class: 'refusal-best', text: best }) : null,
    warnings.length ? el('div', { class: 'warnings' }, warnings) : null,
    el('ul', { class: 'next-steps' },
      el('li', {}, el('a', { href: '#library', text: 'Search the Library for a keyword' })),
      el('li', { text: 'Try naming a method, target or property' })),
    el('p', { class: 'meta', text: `No checkable claims. Verifier: ${verifierText(a.verifier)}` }));
}
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
/* The status line for a finished /ask, read out by the form's live region. A list of titles
   (listMode) reads '6 matching titles, best match 10.0/10', with ', 1 warning' only when there is
   one. */
export function askSummary(a) {
  const sources = Array.isArray(a.sources) ? a.sources : [];
  const n = trustWarnings(a).length;
  const w = plural(n, 'warning', 'warnings');
  if (a.claims === 0) {
    // counts what the sources list shows: the near matches, or every source of a payload that
    // marks some as cited
    const anyCited = sources.some((s) => s.cited !== false);
    const listed = anyCited ? sources.length : nearMatches(sources).length;
    const what = listed ? `${plural(listed, anyCited ? 'source' : 'near match', anyCited ? 'sources' : 'near matches')} shown` : 'no near matches';
    return `Declined to answer: ${what}${n ? ', ' + w : ''}`;
  }
  if (listMode(a)) {
    const titles = sources.filter((s) => s.cited !== false).length;
    const best = isNum(a.top_relevance) ? `, best match ${rel10(a.top_relevance)}` : '';
    return `${plural(titles, 'matching title', 'matching titles')}${best}${n ? ', ' + w : ''}`;
  }
  const lead = leadsWithMatch(a) ? `best match ${rel10(a.top_relevance)}` : `grounding ${pct(groundingOf(a))}`;
  return `Answer ready: ${plural(sources.length, 'source', 'sources')}, ${lead}, ${w}`;
}
export const ASK_TIMEOUT_MS = 300000;
export const GROUNDING_DELAY_MS = 400;
export const START_HERE = 'Start here: ask a question about the papers. Every sentence in the answer cites a paper.';
/* Each example's content words appear in titles of the corpus, so it also gives an on-topic answer
   on the titles-only public copy. */
export const EXAMPLES = ['What limits protein-ligand binding affinity prediction?',
  'Which models predict blood-brain barrier permeability?',
  'How is Bayesian optimization used for materials discovery?'];
export const FILLED = 'Filled in. Press Ask to send.';
export const ASK_BLURB = 'A cited answer from the papers on this server. Each sentence is checked against the passage it cites.';
export const ASK_BLURB_TITLES = 'Finds papers whose titles match your question. This copy has titles only, so there are no passages to quote or check.';
/* True for a /health that says answers will be lists of titles: no language model and a
   titles-only corpus. */
export const titlesOnlyStub = (h) => Boolean(h && h.privacy && h.privacy.llm === 'stub' && h.corpus && h.corpus.titles_only);
export const ASK_HELP = ENTER_HINT;
export const K_HELP = 'How many passages are retrieved; more gives broader but looser answers.';
export const FOLLOW_UP_NOTE = 'Earlier questions are not remembered, so a follow-up question must repeat any context it needs.';
export const PLACEHOLDER_CAPTION = 'Finding passages and checking each sentence against its source';
export const QUESTION_MAX = 4000;
export const NON_LATIN_NOTE = 'Without a language model the search matches English words only.';
export const BACK_NOTE = 'The server is back. Press Ask to send the question again.';
export const PREVIOUS_NOTE = 'The result below is from your previous request.';
/* The type of a result, for the eyebrow above the echoed question. */
export const resultType = (a, asList) => (isExtractive(a) && a.claims !== 0 ? (asList ? 'Matching titles' : 'Quoted passages') : 'Answer');
/* The result heading: an h2 (focusable from script) whose first line is the eyebrow naming the
   result's type and whose second is the question in quotes, cut at ECHO_MAX characters. */
export function askHeading(type, question) {
  return el('h2', { class: 'result-head', tabindex: -1 },
    el('span', { class: 'eyebrow', text: type }), el('span', { class: 'echo', text: `“${clipText(question, ECHO_MAX)}”` }));
}
/* A failed request: 'Request failed' and the sentence; when the server sent its own detail, the
   sentence is what to do next (or a plain 'The server could not answer this request.') and the
   detail follows on a muted 'Server said: …' line. */
export function requestErrorBox(message, err) {
  const msg = String(message || '');
  const detail = err && err.message === msg && err.body && typeof err.body.detail === 'string' ? err.body.detail.trim() : '';
  let sentence = msg;
  let said = '';
  if (detail && msg.startsWith(detail)) {
    sentence = msg.slice(detail.length).replace(/^[.\s]+/, '') || 'The server could not answer this request.';
    said = detail;
  }
  return el('div', { class: 'error', role: 'alert' }, el('b', { text: 'Request failed' }), ' ', sentence,
    said ? el('p', { class: 'server-said', text: `Server said: ${said}` }) : null);
}
/* The demo-mode notice's slot: filled from lastHealth() at render and from each 'health:update'.
   A notice already showing stays (its Dismiss button keeps focus); a /health saying a model is
   connected removes it; a failed /health (detail null) changes nothing. The document listener
   removes itself at the first 'health:update' after the slot, once in the page, has left it, so
   rendering Ask again does not pile up listeners. The slot counts as in the page once it is
   connected at an update or right after render (a microtask, by when the router has appended a
   screen it built detached); it is never removed before that, because the first /health can
   arrive after render. `also(h)`, when given, runs on the same /health payloads (the page
   description follows it), so the screen keeps one listener. */
function demoSlot(also = null) {
  const slot = el('div');
  let attached = false;
  const sync = (h) => {
    if (!h) return;
    if (typeof also === 'function') also(h);
    const stub = !!(h.privacy && h.privacy.llm === 'stub');
    if (!stub) slot.replaceChildren();
    else if (!slot.firstChild) {
      const n = demoModeNotice(h.privacy, { screen: 'ask', titlesOnly: Boolean(h.corpus && h.corpus.titles_only) });
      if (n) slot.append(n);
    }
  };
  const onHealth = (e) => {
    if (slot.isConnected) attached = true;
    else if (attached) { document.removeEventListener('health:update', onHealth); return; }
    sync(e.detail);
  };
  sync(lastHealth());
  document.addEventListener('health:update', onHealth);
  queueMicrotask(() => { if (slot.isConnected) attached = true; });
  return slot;
}
/* On a phone (PHONE_MQ) the form goes first in `box`, before the notice and the examples, so the
   field and its button are on screen at first paint; above it the form stays last. The other
   children are moved, not the form, so a field being typed in keeps focus; a moved child that
   had focus gets it back. `opts.when()`, when given, must also be true for the form to go first
   (Hypothesize keeps its 'Not available' panel above the disabled form); `opts.onPlace` receives
   the function that re-applies the order, for the caller to run when that changes. Returns `box`. */
export const PHONE_MQ = '(max-width: 760px)';
export function phoneFormFirst(box, form, { when = null, onPlace = null } = {}) {
  if (typeof window.matchMedia !== 'function') return box;
  const mq = window.matchMedia(PHONE_MQ);
  const place = () => {
    const others = [...box.children].filter((c) => c !== form);
    const first = box.firstElementChild === form;
    const want = mq.matches && (typeof when !== 'function' || Boolean(when()));
    if (want === first || !others.length) return;
    const active = document.activeElement;
    if (want) form.after(...others); else form.before(...others);
    if (active && active !== document.activeElement && active.isConnected) active.focus({ preventScroll: true });
  };
  place();
  if (typeof onPlace === 'function') onPlace(place);
  // app.js mounts each screen once and keeps it, so this is one listener per screen; a box that
  // has been taken out of the page (a screen built again, as in tests) drops its listener.
  const onChange = () => {
    if (box.isConnected) place();
    else if (typeof mq.removeEventListener === 'function') mq.removeEventListener('change', onChange);
  };
  if (typeof mq.addEventListener === 'function') mq.addEventListener('change', onChange);
  return box;
}
const coarsePointer = () => typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches;
/* Example buttons under a 13 px 'Try:' lead: a click fills the field (nothing is sent), says so in
   the status slot and, on a fine pointer, focuses the field (on a touch screen focus would open
   the keyboard over the Ask button). */
export function exampleButtons(field, texts, status, filled, label) {
  const fill = (text) => () => {
    field.value = text;
    field.dispatchEvent(new Event('input', { bubbles: true }));
    if (status && !(field.form && field.form.dataset.busy)) status.textContent = filled;
    if (!coarsePointer()) field.focus();
  };
  return el('div', { class: 'examples', role: 'group', 'aria-label': label },
    texts.map((text) => el('button', { type: 'button', text, onclick: fill(text) })));
}
/* The 'Start here' line and the example questions before the first answer; after it, the examples
   move into a closed 'Example questions' disclosure and the 'Start here' line goes. */
function examples(question, status) {
  const buttons = exampleButtons(question, EXAMPLES, status, FILLED, 'Example questions');
  const box = el('div', { class: 'ask-examples' }, el('p', { class: 'start-here', text: START_HERE }),
    el('p', { class: 'examples-lead', text: 'Try:' }), buttons);
  let folded = false;
  const fold = () => {
    if (folded) return;
    folded = true;
    box.replaceChildren(el('details', { class: 'examples-more' }, el('summary', { text: 'Example questions' }), buttons));
  };
  return { box, fold };
}
export function renderAsk(main) {
  const question = el('textarea', { name: 'question', id: 'ask-question', required: true, rows: 3, enterkeyhint: 'send',
    placeholder: `e.g. ${EXAMPLES[0]}`, 'aria-describedby': 'ask-help' });
  const k = numberInput('k', 6, { min: 1, max: 50, required: true, id: 'ask-k', inputmode: 'numeric', 'aria-describedby': 'ask-k-help' });
  const submit = el('button', { type: 'submit', class: 'primary', text: 'Ask' });
  const status = el('span');
  const errSlot = el('div');                     // a failed request; the previous answer stays below it
  const out = el('div', { class: 'section ask-result' });
  const form = el('form', { novalidate: true, class: 'ask-form' },
    el('label', { class: 'field', for: 'ask-question' }, el('span', { text: 'Question' }), question), lengthCounter(question, QUESTION_MAX),
    el('div', { class: 'form-actions ask-actions' }, submit,
      el('label', { class: 'field field-inline', for: 'ask-k' }, el('span', { text: 'Passages' }), k),
      el('div', { class: 'ask-status' }, status)),
    el('p', { class: 'help' }, el('span', { id: 'ask-help', class: 'kbd-hint', text: ASK_HELP }), ' ', el('span', { id: 'ask-k-help', text: K_HELP })));
  const ex = examples(question, status);
  submitOnEnter(question, form);
  /* The ask-grounding mark of the request in flight: a placeholder with the result's footprint is
     mounted into `out` after GROUNDING_DELAY_MS when `out` is empty then; stop() is safe at any time
     and more than once. Each request has its own mark, so a request still settling after 'Stop
     waiting' cannot stop a newer one's. */
  let grounding = null;
  const groundingMark = () => {
    let box = null;
    let handle = null;
    const timer = setTimeout(() => {
      if (out.childNodes.length) return;               // an earlier answer is on screen, kept as stale
      const [host] = animHosts(1, 48);
      box = el('div', { class: 'ask-placeholder' }, el('div', { class: 'ph-main' }, host, el('p', { class: 'muted', text: PLACEHOLDER_CAPTION })));
      out.append(box);
      handle = mountAnim(host, 'ask-grounding', { loop: true });
    }, GROUNDING_DELAY_MS);
    const mark = { stop() {
      clearTimeout(timer);
      if (handle) handle.destroy();
      if (box) box.remove();
      handle = box = null;
      if (grounding === mark) grounding = null;
    } };
    return mark;
  };
  // A field the message is already shown under (requiredText, wholeNumber) gets no error box.
  const shownInline = (msg) => [...form.querySelectorAll('[aria-invalid]')].some((n) => {
    const id = n.dataset && n.dataset.errorId;
    const m = id ? document.getElementById(id) : null;
    return m && m.textContent === msg;
  });
  // An error (or a timeout, which wireForm reports before the request itself settles) replaces the mark.
  let unreachableShown = false;     // the error box says the server could not be reached
  let lastError = null;             // the ApiError of the last failed request, for its server detail
  form.addEventListener('apierror', (e) => {
    if (grounding) grounding.stop();
    if (shownInline(e.detail)) return;
    const box = requestErrorBox(e.detail, lastError);
    errSlot.replaceChildren(...[box, out.childNodes.length ? el('p', { class: 'muted', text: PREVIOUS_NOTE }) : null].filter(Boolean));
    unreachableShown = e.detail === UNREACHABLE;
  });
  // A browser validation pass or a new edit makes the error box stale.
  form.addEventListener('invalid', () => errSlot.replaceChildren(), true);
  question.addEventListener('input', () => {
    if (errSlot.querySelector('.error')) { errSlot.replaceChildren(); unreachableShown = false; }
  });
  // When the server answers again, the 'could not reach' box is replaced by a line saying so.
  document.addEventListener('api:reachable', () => {
    if (!unreachableShown || !errSlot.isConnected) return;
    unreachableShown = false;
    errSlot.replaceChildren(el('p', { class: 'muted', text: BACK_NOTE }));
  });
  wireForm(form, submit, status, async (fd, { signal }) => {
    errSlot.replaceChildren();
    unreachableShown = false;
    lastError = null;
    const asked = requiredText(fd, 'question', { empty: 'Enter a question.', max: QUESTION_MAX, noun: 'question' }, question);
    const body = { question: asked, k: wholeNumber(fd, 'k', 'Passages', 1, 50, k) };
    const mark = groundingMark();
    grounding = mark;
    let a;
    try {
      a = await api('/ask', body, { signal });
    } catch (err) {
      lastError = err;
      throw err;
    } finally {
      mark.stop();
    }
    out.replaceChildren(...askResult(a, asked));
    ex.fold();
    revealResult(out.querySelector('h2'));
    return askSummary(a);
  }, { result: out, timeoutMs: ASK_TIMEOUT_MS });
  const head = screenHead('Ask', ASK_BLURB);
  const blurb = head.querySelector('p');
  // The description follows /health: a titles-only corpus without a model lists titles.
  const syncBlurb = (h) => { blurb.textContent = titlesOnlyStub(h) ? ASK_BLURB_TITLES : ASK_BLURB; };
  main.append(head, phoneFormFirst(el('div', { class: 'stack ask-top' }, demoSlot(syncBlurb), ex.box, form), form), errSlot, out);
  return question;
}
/* The nodes of one /ask result: the heading block, then the answer beside its trust panel (or the
   refusal block), then the sources. */
export function askResult(a, asked = '') {
  const sources = Array.isArray(a.sources) ? a.sources : [];
  const declined = a.claims === 0;
  const asList = listMode(a);
  const head = el('div', { class: 'result-headblock' }, askHeading(resultType(a, asList), a.question || asked),
    el('p', { class: 'muted follow-up', text: FOLLOW_UP_NOTE }),
    declined ? null : trustLine(a));
  // A question with no Latin letter that found nothing: the keyless search matches English words.
  const nonLatin = declined && !sources.length && !/[A-Za-z]/.test(asked) && isExtractive(a)
    ? el('p', { class: 'muted', text: NON_LATIN_NOTE }) : null;
  if (declined) {
    return [head, refusalBlock(a), nonLatin, sources.length ? section('Sources', sourcesList(sources, a.relevance_method)) : null].filter(Boolean);
  }
  const body = answerBlock(a.answer, sources, { asList, quotes: isExtractive(a), method: a.relevance_method });
  const rest = sourcesList(sources, a.relevance_method, { answer: isExtractive(a) && !asList ? a.answer : '', skipCited: asList });
  return [head, el('div', { class: 'split ask-split' }, el('div', { class: 'answer-col' }, body), trustPanel(a)),
    rest ? section(asList ? 'Other sources' : 'Sources', rest) : null].filter(Boolean);
}
