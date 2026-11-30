/* Hypothesize screen: literature-grounded hypothesis cards.

   POST /hypothesize answers {goal, requested, generator, writer, degraded, empty_reason,
   hypotheses}; each hypothesis has statement, score, novelty, feasibility, kind, rationale and
   supporting, a list of {key, title, year, url} objects ({key} alone for a key the corpus does not
   hold). With no hypotheses, empty_reason 'titles_only' says the corpus has no abstracts and no
   model is connected (no goal can succeed); anything else gets NO_HYPOTHESES. */
import { safeHref, el, extLink, num, emptyBox, chip, screenHead, field, numberInput, constant, demoModeNotice, showNotice, plainTitle, ARXIV_ID, EXTRACTIVE_STUB } from './dom.js';
import { api, UNREACHABLE } from './api.js';
import { lastHealth } from './health.js';
import { wireForm, submitOnEnter, resultHeading, showFormError, wholeNumber, requiredText, lengthCounter, revealResult, clipText, ECHO_MAX, ENTER_HINT } from './forms.js';

// Looser than ledger.js's DOI (any registrant length, not 4-9 digits); the two are not interchangeable.
const DOI = /^10\.\d+\/\S+$/i;
export { EXTRACTIVE_STUB };
// ---------- Hypothesize ----------
/* The web address for a supporting key without a usable url: an arXiv id gives its abstract page,
   a DOI its doi.org page, anything else ''. */
export function idHref(key) {
  const s = String(key || '').trim();
  if (ARXIV_ID.test(s)) return safeHref('https://arxiv.org/abs/' + s);
  if (DOI.test(s)) return safeHref('https://doi.org/' + s);
  return '';
}
export const SHORT_TITLE_MAX = 60;
/* A title cut to at most SHORT_TITLE_MAX characters at a word boundary, ending in an ellipsis. */
export function shortTitle(title) {
  const s = String(title || '').trim().replace(/\s+/g, ' ');
  if (s.length <= SHORT_TITLE_MAX) return s;
  const cut = s.slice(0, SHORT_TITLE_MAX - 1);
  const space = cut.lastIndexOf(' ');
  return (space >= SHORT_TITLE_MAX * 0.5 ? cut.slice(0, space) : cut).trimEnd() + '…';
}
/* A supporting paper as a chip. `item` is {key, title, year, url} (a bare key string is read as
   {key}). The text is '<short title> (<year>)' when the paper has a title, else the key; the chip
   is a new-tab link to the paper's url (absolute http(s) only, through safeHref), else to its
   arXiv or doi.org page when the key is such an id, else plain text. The title attribute carries
   the full title and the key. */
export function supportLink(item) {
  const it = item && typeof item === 'object' ? item : { key: item };
  const key = it.key == null ? '' : String(it.key);
  const title = typeof it.title === 'string' ? plainTitle(it.title) : '';
  const year = it.year != null && it.year !== '' ? ` (${it.year})` : '';
  const text = title ? shortTitle(title) + year : key;
  const tip = title ? `${title}${year}${key ? ' [' + key + ']' : ''}` : null;
  const href = safeHref(it.url) || idHref(key);
  return href ? extLink(href, text, { class: 'chip', title: tip }) : el('span', { class: 'chip', title: tip }, text);
}
/* The question 'Ask about this' puts in the Ask field, built from the statement without its
   [citation key] tags: 'Test whether X can advance: G' becomes 'What evidence is there that X can
   advance: G?', and any other statement 'What evidence supports this: <statement>?'. The '…' of a
   finding the server cut short is dropped before its closing quote mark, so the question does not
   stop mid-sentence. */
export function askText(statement) {
  const s = String(statement || '').replace(/\s*\[[^\]]*\]/g, '').replace(/\s*…(?=["”])/g, '')
    .replace(/\s+/g, ' ').trim().replace(/[.?!]+$/, '');
  if (!s) return '';
  const m = /^Test whether\s+(.*)$/i.exec(s);
  return m ? `What evidence is there that ${m[1]}?` : `What evidence supports this: ${s}?`;
}
export const REPLACED_DRAFT = 'Replaced your draft question.';
/* Go to the Ask screen and fill its question field with askText(statement), without submitting.
   A different draft already in the field is replaced, and a notice with Undo puts it back. The
   router (app.js) mounts Ask on the hashchange; this listener, added later, then finds the field
   and focuses it. */
export function askAbout(statement) {
  const text = askText(statement);
  const fill = () => {
    const q = document.querySelector('[data-screen="ask"] textarea[name="question"]');
    if (!q) return;
    const draft = String(q.value || '');
    q.value = text;
    q.dispatchEvent(new Event('input', { bubbles: true }));
    q.focus();
    if (draft.trim() && draft.trim() !== text) {
      showNotice(REPLACED_DRAFT, { action: { label: 'Undo', onclick: () => {
        q.value = draft;
        q.dispatchEvent(new Event('input', { bubbles: true }));
        q.focus();
      } } });
    }
  };
  if (location.hash === '#ask') { fill(); return; }
  window.addEventListener('hashchange', fill, { once: true });
  location.hash = '#ask';
}
/* Every card has an h3, so heading navigation reaches each hypothesis: the statement itself, once.
   A statement longer than ECHO_MAX characters (a model's statement has no length limit) is cut in
   the heading and printed in full under it. `hidden` names the
   fields left off the card because they are the same on every card: any of score, novelty,
   feasibility and kind. */
export function hypothesisCard(h, hidden) {
  const metric = (label, key) => (hidden.has(key) ? null : el('span', {}, label + ' ', el('b', { text: num(h[key]) })));
  const metrics = [metric('score', 'score'), metric('novelty', 'novelty'), metric('feasibility', 'feasibility')].filter(Boolean);
  const support = Array.isArray(h.supporting) ? h.supporting : [];
  const statement = String(h.statement || '').trim();
  const kind = h.kind && !hidden.has('kind') ? chip(`Kind: ${h.kind}`, 'chip-accent') : null;
  return el('article', { class: 'card stack' },
    kind ? el('div', { class: 'row' }, kind) : null,
    el('h3', { text: clipText(statement, ECHO_MAX) }),
    statement.length > ECHO_MAX ? el('p', { class: 'statement', text: statement }) : null,
    metrics.length ? el('div', { class: 'meta' }, metrics) : null,
    support.length ? el('div', { class: 'chips', role: 'group', 'aria-label': 'Supporting papers' }, support.map(supportLink)) : el('span', { class: 'muted', text: 'No supporting passages' }),
    h.rationale && el('details', {}, el('summary', { text: 'Rationale' }), el('p', { class: 'prose', text: h.rationale })),
    el('div', { class: 'row' }, el('button', { type: 'button', class: 'link', onclick: () => askAbout(statement) }, 'Ask about this')));
}
/* The three numbers on a card, as reasoning/hypotheses.py computes them (Hypothesis.score in
   types.py, feasibility(), _novelties()). */
export const METRICS_ITEMS = [
  ['novelty', '1 − the highest similarity between the statement and a retrieved passage of another paper '
    + '(0.5 when no other paper was retrieved; it is not a prior-art search).'],
  ['feasibility', '0.6 × specific-claim check (1 for a measurable claim about a named method, number or chemical or '
    + 'biological entity, else 0.4) + 0.4 × supporting papers ÷ 3 (at most 1).'],
  ['score', '0.6 × novelty + 0.4 × feasibility.'],
];
export const METRICS_NOTE = 'All three are heuristics from 0 to 1, not model judgements.';
export const METRICS_EXPLAINED = METRICS_ITEMS.map(([k, v]) => `${k} = ${v}`).join(' ') + ' ' + METRICS_NOTE;
export const metricsHelp = () => el('details', { class: 'metrics-help' },
  el('summary', { text: 'What these numbers mean' }),
  el('ul', {}, METRICS_ITEMS.map(([k, v]) => el('li', {}, el('b', { text: k }), ` = ${v}`))),
  el('p', { class: 'muted', text: METRICS_NOTE }));
export const NO_HYPOTHESES = 'No hypotheses could be grounded for this goal: no passage in the corpus is relevant enough. '
  + 'Name the target, property or method, or check Library for coverage.';
export const TITLES_ONLY_EMPTY = 'This copy of the corpus has titles only, so there are no passages to build hypotheses from '
  + 'without a language model. Connect a model (see "Connect a local model (Ollama)" in phase0/README.md) or load a corpus with abstracts.';
export const shortfallText = (count) => `Only ${count} grounded ${count === 1 ? 'hypothesis' : 'hypotheses'} found for this goal.`;
export const QUOTED_HEADING = 'Hypotheses from quoted passages (no model synthesis) for:';
export const EXTRACTIVE_NOTE = 'Each hypothesis pairs your goal with a sentence copied from a retrieved passage. '
  + 'No model read or combined them; the numbers below are heuristics, not judgements.';
export const DEGRADED_NOTE = 'The configured model produced no usable hypotheses, so these were built from quoted passages instead.';
/* The result of one /hypothesize: the heading naming the goal (and, when no model wrote the
   statements, saying so), the extractive and degraded notes, the shortfall note when fewer came
   back than were asked for, the metric definitions and the cards. `requested` is the n sent; the
   server's echo (r.requested) wins when present. */
export function hypothesizeResult(r, asked, requested) {
  const hyps = Array.isArray(r.hypotheses) ? r.hypotheses : [];
  const want = Number.isInteger(r.requested) ? r.requested : requested;
  const hidden = new Set(['score', 'novelty', 'feasibility', 'kind'].filter((k) => constant(hyps, k)));
  const quoted = r.writer === EXTRACTIVE_STUB && hyps.length > 0;
  const notes = [];
  if (r.degraded) notes.push(el('div', { class: 'warning danger' }, el('b', { text: 'Ran degraded' }), DEGRADED_NOTE));
  if (quoted) notes.push(el('div', { class: 'warning warn' }, el('b', { text: 'Copied text, not written by a model' }), EXTRACTIVE_NOTE));
  const commonKind = hidden.has('kind') && hyps[0].kind ? el('p', { class: 'muted', text: `All hypotheses are of kind: ${hyps[0].kind}` }) : null;
  const empty = r.empty_reason === 'titles_only' ? TITLES_ONLY_EMPTY : NO_HYPOTHESES;
  return el('div', { class: 'stack' }, resultHeading(quoted ? QUOTED_HEADING : 'Hypotheses for:', r.goal || asked),
    notes.length ? el('div', { class: 'warnings' }, notes) : null,
    hyps.length && Number.isInteger(want) && hyps.length < want ? el('p', { class: 'muted shortfall', text: shortfallText(hyps.length) }) : null,
    hyps.length ? metricsHelp() : null,
    commonKind,
    hyps.length ? el('div', { class: 'card-grid' }, hyps.map((h) => hypothesisCard(h, hidden))) : emptyBox(empty));
}
export const HYPOTHESIZE_TIMEOUT_MS = 300000;
/* The status line for a finished /hypothesize, read out by the form's live region. */
export const hypothesizeSummary = (count) => (count ? `${count} ${count === 1 ? 'hypothesis' : 'hypotheses'} ready` : 'No hypotheses');
export const HYPOTHESIZE_BLURB = 'Untested ideas drawn from the papers. Nothing on this screen is tested; '
  + 'the Research screen tests structured claims against a simulator.';
export const N_LABEL = 'Number of hypotheses (1-20)';
export const GOAL_MAX = 4000;
export const BACK_NOTE = 'The server is back. Press Generate to send the goal again.';
export function renderHypothesize(main) {
  const goal = el('textarea', { name: 'goal', required: true, rows: 2, placeholder: 'e.g. Improve selectivity of kinase inhibitors without losing potency', 'aria-describedby': 'hypothesize-help' });
  const n = numberInput('n', 5, { min: 1, max: 20, required: true });
  const submit = el('button', { type: 'submit', class: 'primary', text: 'Generate' });
  const status = el('span');
  const notice = el('div');                      // the demo-mode notice while no language model is connected
  const errSlot = el('div');                     // a failed request; the previous hypotheses stay below it
  const out = el('section', { class: 'section' });   // its first heading is the h2 from resultHeading
  const form = el('form', {}, field('Research goal', goal), lengthCounter(goal, GOAL_MAX),
    el('div', { class: 'row' }, field(N_LABEL, n), el('div', { class: 'form-actions' }, submit, status)),
    el('p', { class: 'help', id: 'hypothesize-help', text: ENTER_HINT }));
  submitOnEnter(goal, form);
  let unreachableShown = false;
  form.addEventListener('apierror', (e) => { showFormError(errSlot, out, e.detail); unreachableShown = e.detail === UNREACHABLE; });
  document.addEventListener('api:reachable', () => {
    if (!unreachableShown || !errSlot.isConnected) return;
    unreachableShown = false;
    errSlot.replaceChildren(el('p', { class: 'muted', text: BACK_NOTE }));
  });
  wireForm(form, submit, status, async (fd, { signal }) => {
    errSlot.replaceChildren();
    unreachableShown = false;
    const asked = requiredText(fd, 'goal', { empty: 'Enter a research goal.', max: GOAL_MAX, noun: 'goal' }, goal);
    const want = wholeNumber(fd, 'n', 'Number of hypotheses', 1, 20);
    const r = await api('/hypothesize', { goal: asked, n: want }, { signal });
    out.replaceChildren(hypothesizeResult(r, asked, want));
    revealResult(out.querySelector('h2'));
    return hypothesizeSummary(Array.isArray(r.hypotheses) ? r.hypotheses.length : 0);
  }, { result: out, timeoutMs: HYPOTHESIZE_TIMEOUT_MS });
  // The notice follows /health: shown while privacy.llm is 'stub', until dismissed for this tab;
  // on a titles-only corpus it also says that no hypothesis can be built without a model.
  const showDemoNotice = (h) => {
    if (notice.contains(document.activeElement)) return;       // keep the notice the user is on
    notice.replaceChildren(...[demoModeNotice(h && h.privacy,
      { screen: 'hypothesize', titlesOnly: Boolean(h && h.corpus && h.corpus.titles_only) })].filter(Boolean));
  };
  showDemoNotice(lastHealth());
  document.addEventListener('health:update', (e) => showDemoNotice(e.detail));
  main.append(screenHead('Hypothesize', HYPOTHESIZE_BLURB), el('div', { class: 'stack hyp-top' }, notice, form), errSlot, out);
  return goal;
}
