/* Ask screen: a cited answer with its trust panel and sources. When no language model wrote the
   answer (the server's `writer` is 'extractive-stub') the screen says so: the result is headed as
   quoted passages and the trust panel explains that 100% grounding is automatic for quoted text.
   A refusal (claims 0) quotes nothing, so it keeps the 'Answer to:' heading and neither block.
   While /health reports no language model (privacy.llm 'stub') the demo-mode notice sits at the
   top of the screen (with a titles-only sentence when /health corpus.titles_only is true).
   A quoted answer whose every cited passage is just its paper's title (the public, titles-only
   copy of the corpus) is shown as a list, one title per line, and a source whose passage is its
   title has no 'Show cited passage'. On a refusal the sources that share no word with the
   question (relevance 0) are left out of 'Nearest matches'.
   While a question is pending and the result area is empty (no earlier answer kept on screen as
   stale), the ask-grounding animation (96 px, aria-hidden) fills the area from GROUNDING_DELAY_MS
   on; it is destroyed when the request settles, either way, before the answer or the error is
   shown. The 'Working…' text in the form row carries the message. */
import { reducedMotion, safeHref, el, extLink, isNum, pct, rel10, emptyBox, screenHead, section, field, numberInput, demoModeNotice, animHosts, plainTitle, EXTRACTIVE_STUB } from './dom.js';
import { api, UNREACHABLE } from './api.js';
import { lastHealth, degradedMessage } from './health.js';
import { wireForm, submitOnEnter, resultHeading, showFormError, wholeNumber, requiredText, lengthCounter, revealResult, ENTER_HINT } from './forms.js';
import { mountAnim } from './anim.js';

// ---------- Ask ----------
export { EXTRACTIVE_STUB };
export const WORD_OVERLAP = 'word-overlap';
const isExtractive = (a) => a.writer === EXTRACTIVE_STUB;
/* A relevance number with what it measures: 'word overlap 5.0/10' when the server scored it as the
   share of the question's content words found in the passage (relevance_method 'word-overlap'),
   else 'relevance 5.0/10'. */
export const relevanceLabel = (x, method) => `${method === WORD_OVERLAP ? 'word overlap' : 'relevance'} ${rel10(x)}`;

function reveal(node) {
  node.scrollIntoView({ block: 'center', behavior: reducedMotion ? 'auto' : 'smooth' });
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
  for (const m of para.matchAll(CITE_MARK)) {
    const group = m[0];
    const markers = markerNumbers(group).map((x) => 'P' + x);
    const paren = group.startsWith('(');
    if (!markers.length || (paren && !markers.every((mk) => known.has(mk)))) continue;   // prose, not a citation
    if (!markers.some((mk) => known.has(mk))) continue;          // e.g. [P9] with no P9: stays text
    node.append(para.slice(last, m.index));
    const end = m.index + group.length;
    const punct = /^[.,;:]/.exec(para.slice(end));
    const cite = el('span', { class: 'cite' });
    markers.forEach((mk, i) => {
      if (i) cite.append(' ');
      cite.append(known.has(mk) ? markerButton(mk) : mk);
    });
    if (punct) cite.append(punct[0]);
    node.append(cite);
    last = end + (punct ? punct[0].length : 0);
  }
  node.append(para.slice(last));
  return node;
}
const norm = (t) => String(t || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
/* True when a source's passage is only its paper's title (a titles-only corpus). */
export const passageIsTitle = (s) => Boolean(s && s.title && s.passage) && norm(s.passage) === norm(s.title);
/* With `asList` (every cited source's passage is its title) each cited sentence is one list item. */
export function answerBlock(text, sources, { asList = false } = {}) {
  const known = new Set(sources.map((s) => s.marker));
  const wrap = el('div', { class: 'answer' });
  if (asList) {
    const items = String(text || '').split(/(?<=\[P\d[^\]]*\]\.?)\s+(?=\S)/).map((x) => x.trim()).filter(Boolean);
    wrap.append(el('ul', { class: 'title-list' }, items.map((it) => citedLine(el('li'), it, known))));
    return wrap;
  }
  for (const para of String(text || '').split(/\n{2,}/)) wrap.append(citedLine(el('p'), para, known));
  return wrap;
}
export const EXTRACTIVE_NOTE = 'These sentences are copied from the retrieved passages. No model read or combined them, so 100% grounding is automatic here.';
export const STUB_VERIFIER_NOTE = 'Grounding here compares words, not meaning. Set AISCI_VERIFY=llm on the server for a meaning-based check.';
export const OFF_TOPIC_NOTE = 'The best passage contains fewer than 70% of the content words in your question. The passages may be about something else.';
export const WORD_OVERLAP_NOTE = "Share of your question's content words found in the best passage, not topical relevance.";
/* Notes that hold for every answer while no model is connected, as [kind, title, body]: shown in
   the trust panel above the warnings in a neutral style (kind 'note'), and not counted as
   warnings. */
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
  if (a.relevance_weak && !declined) warnings.push(['warn', 'Possibly off-topic', OFF_TOPIC_NOTE]);
  if (a.relevance_marginal) warnings.push(['warn', 'Marginally on-topic', `Best passage ${relevanceLabel(a.top_relevance, a.relevance_method)}. The corpus may not cover this question; the answer may be padding.`]);
  const unv = Array.isArray(a.unverified) ? a.unverified : [];
  if (unv.length) {
    warnings.push(['danger', `${unv.length} claim${unv.length === 1 ? '' : 's'} not verified against sources`,
      el('ul', {}, unv.map((c) => el('li', { text: c })))]);
  }
  return warnings;
}
/* The best passage's relevance, labelled with what it measures; under word overlap a muted line
   says it is not topical relevance. Null when nothing was retrieved (no number to show). */
function topRelevance(a) {
  if (!isNum(a.top_relevance)) return null;
  const overlap = a.relevance_method === WORD_OVERLAP;
  return el('div', { class: 'top-relevance' },
    el('div', { class: 'meta' }, el('span', {}, 'Top relevance: ', el('b', { text: overlap ? `word overlap ${rel10(a.top_relevance)}` : rel10(a.top_relevance) }))),
    overlap ? el('p', { class: 'muted', text: WORD_OVERLAP_NOTE }) : null);
}
/* a.claims is the number of checkable claims (/ask). 0 means the system declined to answer: there
   is no percentage to show and no "every claim matched" to say. A payload without the field
   (an older server) is treated as having claims. Under the extractive stub a grounding of 1 reads
   '100%' with the muted line 'automatic for copied text' under it. The standing no-model notes
   (trustNotes) sit above the warnings and are not counted as warnings. */
export const verifierText = (v) => (v === 'stub' ? 'word matching (stub)' : (v || 'unknown'));
export function trustPanel(a) {
  const stub = a.verifier === 'stub';
  const declined = a.claims === 0;
  const box = ([kind, title, body]) => el('div', { class: `warning ${kind}` }, el('b', { text: title }), body);
  const noteNodes = trustNotes(a).map(box);
  const warningNodes = trustWarnings(a).map(box);
  const meta = el('div', { class: 'meta' }, el('span', {}, 'Verifier: ', el('b', { text: verifierText(a.verifier) })));
  if (declined) {
    return el('aside', { class: 'card trust', 'aria-label': 'Trust panel' },
      el('div', { class: 'muted', text: 'Grounding' }),
      el('div', { class: 'big', text: 'n/a' }),
      el('p', { class: 'muted explain' }, 'No checkable claims: the system declined to answer.'),
      meta, topRelevance(a), warningNodes.length ? el('div', { class: 'warnings' }, warningNodes) : null);
  }
  const g = isNum(a.grounding) ? a.grounding : a.confidence;
  const automatic = isExtractive(a) && g === 1;
  return el('aside', { class: 'card trust', 'aria-label': 'Trust panel' },
    el('div', { class: 'muted', text: 'Grounding' }),
    el('div', { class: 'big', text: pct(g) }),
    automatic ? el('div', { class: 'muted big-note', text: 'automatic for copied text' }) : null,
    el('div', { class: `bar ${stub ? 'bar-neutral' : ''}`, 'aria-hidden': 'true' }, el('span', { style: `width:${Math.max(0, Math.min(1, g || 0)) * 100}%` })),
    el('p', { class: 'muted explain' }, 'Share of sentences that match their cited passage. This measures faithfulness to the sources, not whether the answer is correct or useful.'),
    meta,
    topRelevance(a),
    el('div', { class: 'warnings' }, noteNodes,
      warningNodes.length ? warningNodes
        : el('div', { class: 'warning calm' }, el('b', { text: 'No warnings raised' }), 'Every claim matched a cited passage.')));
}
/* One source: its marker, citation (a link when the url is absolute http(s)), its relevance
   labelled with what it measures, and, when the server sent the passage, a closed details element
   holding it ('Show cited passage', or 'Show retrieved passage' for a source the answer does not
   cite) with a 'Back to sentence' button that stays hidden until a marker in the answer leads here. */
function sourceItem(s, method) {
  const passage = typeof s.passage === 'string' && s.passage.trim() && !passageIsTitle(s) ? s.passage : '';
  const back = el('button', { type: 'button', class: 'link back', hidden: true, text: 'Back to sentence' });
  back.addEventListener('click', () => backToSentence(s.marker));
  return el('li', { id: 'src-' + s.marker, tabindex: -1 },
    el('code', { text: s.marker }),
    el('span', {}, safeHref(s.url) ? extLink(safeHref(s.url), plainTitle(s.citation || s.url)) : (plainTitle(s.citation || s.url) || '—')),
    el('span', { class: 'rel muted', text: relevanceLabel(s.relevance, method) }),
    passage ? el('details', { class: 'passage' },
      el('summary', { text: s.cited === false ? 'Show retrieved passage' : 'Show cited passage' }),
      el('blockquote', { text: passage }), back) : null);
}
/* Sources split by the server's per-source `cited` flag: the ones the answer cites, and the ones
   retrieved but not cited (they support nothing in the answer). When nothing is cited (a refusal)
   the passages are the nearest matches, not evidence. A payload without `cited` lists every
   source as cited. Each group is its own <ol>, headed by an h3. `method` is the response's
   relevance_method, which names what each source's number measures. */
export const NO_SHARED_WORD = 'No passage shares a word with the question.';
export function sourcesList(sources, method) {
  if (!sources.length) return emptyBox('No sources were retrieved.');
  const cited = sources.filter((s) => s.cited !== false);
  const other = sources.filter((s) => s.cited === false);
  const group = (title, list) => el('div', {}, el('h3', { text: title }), el('ol', { class: 'sources' }, list.map((s) => sourceItem(s, method))));
  if (!cited.length) {
    // a refusal: a passage with no word of the question in it is not a near match
    const near = other.filter((s) => !(isNum(s.relevance) && s.relevance <= 0));
    return near.length ? group('Nearest matches, not used as evidence', near) : emptyBox(NO_SHARED_WORD);
  }
  return el('div', { class: 'stack' }, group('Cited in the answer', cited), other.length ? group('Also retrieved (not cited)', other) : null);
}
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
/* The status line for a finished /ask, read out by the form's live region. */
export function askSummary(a) {
  const n = Array.isArray(a.sources) ? a.sources.length : 0;
  const w = plural(trustWarnings(a).length, 'warning', 'warnings');
  if (a.claims === 0) return `Declined to answer: ${plural(n, 'source', 'sources')} retrieved, ${w}`;
  const g = isNum(a.grounding) ? a.grounding : a.confidence;
  return `Answer ready: ${plural(n, 'source', 'sources')}, grounding ${pct(g)}, ${w}`;
}
export const ASK_TIMEOUT_MS = 300000;
export const GROUNDING_DELAY_MS = 400;
export const START_HERE = 'Start here: ask a question about the papers. Every sentence in the answer cites a paper.';
/* Each example's content words appear in titles of the corpus, so it also gives an on-topic answer
   on the titles-only public copy. */
export const EXAMPLES = ['What limits protein-ligand binding affinity prediction?',
  'Which models predict blood-brain barrier permeability?',
  'How is Bayesian optimization used for materials discovery?'];
export const ASK_BLURB = 'A cited answer from the papers on this server. Each sentence is checked against the passage it cites.';
export const ASK_HELP = `${ENTER_HINT} Earlier questions are not remembered, so a follow-up question must repeat any context it needs.`;
export const QUESTION_MAX = 4000;
export const NON_LATIN_NOTE = 'Without a language model the search matches English words only.';
export const BACK_NOTE = 'The server is back. Press Ask to send the question again.';
/* The demo-mode notice's slot: filled from lastHealth() at render and from each 'health:update'.
   A notice already showing stays (its Dismiss button keeps focus); a /health saying a model is
   connected removes it; a failed /health (detail null) changes nothing. The document listener
   removes itself at the first 'health:update' after the slot, once in the page, has left it, so
   rendering Ask again does not pile up listeners. The slot counts as in the page once it is
   connected at an update or right after render (a microtask, by when the router has appended a
   screen it built detached); it is never removed before that, because the first /health can
   arrive after render. */
function demoSlot() {
  const slot = el('div');
  let attached = false;
  const sync = (h) => {
    if (!h) return;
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
/* The 'Start here' line and one button per example question: a click fills the question box and
   focuses it; nothing is sent. */
function examples(question) {
  const fill = (text) => () => { question.value = text; question.focus(); };
  return el('div', { class: 'stack' }, el('p', { text: START_HERE }),
    el('div', { class: 'examples', role: 'group', 'aria-label': 'Example questions' },
      EXAMPLES.map((text) => el('button', { type: 'button', text, onclick: fill(text) }))));
}
export function renderAsk(main) {
  const question = el('textarea', { name: 'question', required: true, rows: 3, placeholder: `e.g. ${EXAMPLES[0]}`, 'aria-describedby': 'ask-help' });
  const k = numberInput('k', 6, { min: 1, max: 50, required: true });
  const submit = el('button', { type: 'submit', class: 'primary', text: 'Ask' });
  const status = el('span');
  const errSlot = el('div');                     // a failed request; the previous answer stays below it
  const out = el('div', { class: 'section' });
  const form = el('form', {}, field('Question', question), lengthCounter(question, QUESTION_MAX),
    el('div', { class: 'row' }, field('Passages to draw on', k),
      el('div', { class: 'form-actions' }, submit, status)),
    el('p', { class: 'help', id: 'ask-help', text: ASK_HELP }));
  submitOnEnter(question, form);
  /* The ask-grounding mark of the request in flight: mounted into `out` after GROUNDING_DELAY_MS
     when `out` is empty then; stop() is safe at any time and more than once. Each request has its
     own mark, so a request still settling after 'Stop waiting' cannot stop a newer one's. */
  let grounding = null;
  const groundingMark = () => {
    let host = null;
    let handle = null;
    const timer = setTimeout(() => {
      if (out.childNodes.length) return;               // an earlier answer is on screen, kept as stale
      [host] = animHosts(1, 96);
      out.append(host);
      handle = mountAnim(host, 'ask-grounding', { loop: true });
    }, GROUNDING_DELAY_MS);
    const mark = { stop() {
      clearTimeout(timer);
      if (handle) handle.destroy();
      if (host) host.remove();
      handle = host = null;
      if (grounding === mark) grounding = null;
    } };
    return mark;
  };
  // An error (or a timeout, which wireForm reports before the request itself settles) replaces the mark.
  let unreachableShown = false;     // the error box says the server could not be reached
  form.addEventListener('apierror', (e) => {
    if (grounding) grounding.stop();
    showFormError(errSlot, out, e.detail);
    unreachableShown = e.detail === UNREACHABLE;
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
    const asked = requiredText(fd, 'question', { empty: 'Enter a question.', max: QUESTION_MAX, noun: 'question' }, question);
    const body = { question: asked, k: wholeNumber(fd, 'k', 'Passages to draw on', 1, 50) };
    const mark = groundingMark();
    grounding = mark;
    let a;
    try {
      a = await api('/ask', body, { signal });
    } finally {
      mark.stop();
    }
    const sources = Array.isArray(a.sources) ? a.sources : [];
    const cited = sources.filter((s) => s.cited !== false);
    const asList = isExtractive(a) && a.claims !== 0 && cited.length > 0 && cited.every(passageIsTitle);
    const head = resultHeading(isExtractive(a) && a.claims !== 0
      ? (asList ? 'Matching paper titles (no model synthesis) for:' : 'Quoted passages (no model synthesis) for:') : 'Answer to:', a.question || asked);
    // A question with no Latin letter that found nothing: the keyless search matches English words.
    const nonLatin = a.claims === 0 && !sources.length && !/[A-Za-z]/.test(asked) && isExtractive(a)
      ? el('p', { class: 'muted', text: NON_LATIN_NOTE }) : null;
    out.replaceChildren(
      el('div', { class: 'split' }, el('div', {}, head, answerBlock(a.answer, sources, { asList }), nonLatin), trustPanel(a)),
      section('Sources', sourcesList(sources, a.relevance_method)));
    revealResult(head);
    return askSummary(a);
  }, { result: out, timeoutMs: ASK_TIMEOUT_MS });
  main.append(screenHead('Ask', ASK_BLURB), el('div', { class: 'stack ask-top' }, demoSlot(), examples(question), form), errSlot, out);
  return question;
}
