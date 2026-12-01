/* Hypothesize screen: literature-grounded hypotheses as one ranked column of cards.

   POST /hypothesize answers {goal, requested, generator, writer, degraded, empty_reason,
   top_relevance, relevance_method, relevance_weak, hypotheses}; each hypothesis has statement,
   score, novelty, feasibility, kind, rationale and supporting, a list of {key, title, year, url}
   objects ({key} alone for a key the corpus does not hold). With no hypotheses, empty_reason
   'titles_only' says the corpus has no abstracts and no model is connected (no goal can succeed);
   anything else gets NO_HYPOTHESES. While /health says so before anything is sent (privacy.llm
   'stub' and corpus.titles_only), the screen shows a 'Not available on this copy' panel above the
   form and Generate sends nothing. relevance_weak (the best passage holds fewer than 70% of the
   goal's content words, as on Ask) gets the 'Possibly off-topic' notice above the list, which also
   carries the count shortfall when fewer hypotheses came back than were requested; a shortfall
   alone gets the 'Weak match' notice. On a phone (760 px and below) the form comes before the
   demo-mode notice and the example goals (phoneFormFirst in ask.js), but after the 'Not
   available' panel, which says why Generate is off. */
import { safeHref, el, extLink, num, isNum, emptyBox, screenHead, numberInput, demoModeNotice, showNotice, plainTitle, prefersReducedMotion, ARXIV_ID, EXTRACTIVE_STUB } from './dom.js';
import { api, UNREACHABLE } from './api.js';
import { lastHealth } from './health.js';
import { wireForm, submitOnEnter, wholeNumber, requiredText, lengthCounter, revealResult, clipText, ECHO_MAX, ENTER_HINT } from './forms.js';
import { exampleButtons, requestErrorBox, phoneFormFirst, PREVIOUS_NOTE, OFF_TOPIC_TITLE } from './ask.js';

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
/* A supporting paper as a link. `item` is {key, title, year, url} (a bare key string is read as
   {key}). The text is the full plain title when the paper has one, else the key; it is a new-tab
   link to the paper's url (absolute http(s) only, through safeHref), else to its arXiv or doi.org
   page when the key is such an id, else plain text. The title attribute carries the full title,
   the year and the key. */
export function supportLink(item) {
  const it = item && typeof item === 'object' ? item : { key: item };
  const key = it.key == null ? '' : String(it.key);
  const title = typeof it.title === 'string' ? plainTitle(it.title) : '';
  const year = it.year != null && it.year !== '' ? ` (${it.year})` : '';
  const text = title || key;
  const tip = title ? `${title}${year}${key ? ' [' + key + ']' : ''}` : null;
  const href = safeHref(it.url) || idHref(key);
  return href ? extLink(href, text, { class: 'ref', title: tip }) : el('span', { class: 'ref', title: tip }, text);
}
/* One supporting paper in a reference list: the link (clamped to two lines by .refs li) and its
   year in muted text. */
export function refItem(item) {
  const it = item && typeof item === 'object' ? item : { key: item };
  const year = it.year != null && it.year !== '' ? String(it.year) : '';
  return el('li', {}, supportLink(it), year ? el('span', { class: 'ref-year', text: ' ' + year }) : null);
}
export const REFS_SHOWN = 3;
/* 'Supporting papers (N)': the first REFS_SHOWN as a plain list, the rest inside a closed
   'N more' disclosure (out of the tab order until it is opened). */
export function supportList(support) {
  if (!support.length) return el('p', { class: 'muted', text: 'No supporting passages' });
  const head = el('p', { class: 'refs-head', text: `Supporting papers (${support.length})` });
  const shown = support.slice(0, REFS_SHOWN);
  const rest = support.slice(REFS_SHOWN);
  return el('div', { class: 'support', role: 'group', 'aria-label': `Supporting papers (${support.length})` }, head,
    el('ul', { class: 'refs' }, shown.map(refItem)),
    rest.length ? el('details', { class: 'refs-more' }, el('summary', { text: `${rest.length} more` }),
      el('ul', { class: 'refs' }, rest.map(refItem))) : null);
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
/* Go to the Ask screen and fill its question field with `text`, without submitting. A different
   draft already in the field is replaced, and a notice with Undo puts it back. The router (app.js)
   mounts Ask on the hashchange; this listener, added later, then finds the field and focuses it.
   askAbout(statement) does this with askText(statement) ('Ask about this' on a card). */
export const askAbout = (statement) => openAsk(askText(statement));
export function openAsk(text) {
  text = String(text || '');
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
/* The statement the extractive generator writes, 'Test whether the finding "<finding>" [<key>] can
   advance: <goal>', as { finding, key }; null for any other statement (a model's). */
export const FINDING_RE = /^Test whether the finding "([\s\S]*)"\s*\[([^\]]+)\]\s*can advance:/;
export function parseFinding(statement) {
  const m = FINDING_RE.exec(String(statement || '').trim());
  return m && m[1].trim() ? { finding: m[1].trim(), key: m[2].trim() } : null;
}
export const SINGLE_PASSAGE = 'Based on a single passage; novelty not assessed (0.5 used in the score).';
export const NOT_ASSESSED = 'not assessed';
const METRICS = [['score', 'score'], ['novelty', 'novelty'], ['feasibility', 'feasibility']];
/* One hypothesis as a card. Every card has an h3, so heading navigation reaches each hypothesis.
   An eyebrow row comes first: the rank (with `pos` { rank, total }), 'Finding to test' for an
   extractive statement and the kind as plain text. The h3 is the finding (an extractive
   statement: the goal is in the result heading, the source key among the supporting papers, the
   full statement under Rationale) or else the statement, cut at ECHO_MAX characters and printed
   in full under it when longer; it starts with the visually hidden 'Hypothesis n of N:' when the
   position is known. Then the three numbers, each with a neutral bar, the Rationale disclosure
   and 'Ask about this', and the supporting papers. A hypothesis built from a single passage
   (novelty 0.5, the value the server uses when no other paper's passage could be compared, and one
   supporting paper) shows novelty as 'not assessed' with an empty bar, and SINGLE_PASSAGE under
   the numbers. `hidden` names fields to leave off (any of score, novelty, feasibility and kind). */
export function hypothesisCard(h, hidden = new Set(), pos = null) {
  const statement = String(h.statement || '').trim();
  const parsed = parseFinding(statement);
  const support = Array.isArray(h.supporting) ? h.supporting : [];
  const single = h.novelty === 0.5 && support.length === 1;
  const metric = ([label, key]) => {
    if (hidden.has(key)) return null;
    const na = key === 'novelty' && single;
    const share = !na && isNum(h[key]) ? Math.max(0, Math.min(1, h[key])) : 0;
    return el('div', { class: 'metric' },
      el('span', { class: 'metric-l', text: label }),
      el('span', { class: na ? 'metric-v metric-na' : 'metric-v', text: na ? NOT_ASSESSED : num(h[key]) }),
      el('div', { class: 'bar bar-neutral', 'aria-hidden': 'true' }, el('span', { style: `width:${share * 100}%` })));
  };
  const metrics = METRICS.map(metric).filter(Boolean);
  const kind = h.kind && !hidden.has('kind') ? el('span', { class: 'hyp-kind', text: String(h.kind) }) : null;
  const rank = pos && Number.isInteger(pos.rank) ? pos.rank : null;
  const eyebrow = [rank ? el('span', { class: 'rank', 'aria-hidden': 'true', text: String(rank) }) : null,
    parsed ? el('span', { class: 'hyp-label', text: 'Finding to test' }) : null, kind].filter(Boolean);
  const where = rank && pos.total ? el('span', { class: 'sr-only', text: `Hypothesis ${rank} of ${pos.total}: ` }) : null;
  const rationale = h.rationale || parsed ? el('details', { class: 'rationale' }, el('summary', { text: 'Rationale' }),
    parsed ? el('p', { class: 'statement', text: statement }) : null,
    h.rationale ? el('p', { class: 'prose', text: h.rationale }) : null) : null;
  return el('article', { class: 'card hyp-card' },
    eyebrow.length ? el('div', { class: 'hyp-eyebrow' }, eyebrow) : null,
    parsed ? el('h3', { class: 'finding clamp-5' }, where, parsed.finding)
      : el('h3', {}, where, clipText(statement, ECHO_MAX)),
    !parsed && statement.length > ECHO_MAX ? el('p', { class: 'statement', text: statement }) : null,
    metrics.length ? el('div', { class: 'metrics' }, metrics) : null,
    single ? el('p', { class: 'muted single-passage', text: SINGLE_PASSAGE }) : null,
    el('div', { class: 'hyp-actions' }, rationale,
      el('button', { type: 'button', class: 'link', onclick: () => askAbout(statement) }, 'Ask about this')),
    supportList(support));
}
/* The three numbers on a card, as reasoning/hypotheses.py computes them (Hypothesis.score in
   types.py, feasibility(), _novelties()), and what the kind means. */
export const METRICS_ITEMS = [
  ['novelty', '1 − the highest similarity between the statement and a retrieved passage of another paper '
    + '(0.5 when no other paper was retrieved; it is not a prior-art search).'],
  ['feasibility', '0.6 × specific-claim check (1 for a measurable claim about a named method, number or chemical or '
    + 'biological entity, else 0.4) + 0.4 × supporting papers ÷ 3 (at most 1).'],
  ['score', '0.6 × novelty + 0.4 × feasibility.'],
];
export const KIND_ITEM = ['kind', 'how the hypothesis was formed; association means a goal paired with a finding, with no causal claim.'];
export const METRICS_NOTE = 'All three are heuristics from 0 to 1, not model judgements.';
export const METRICS_EXPLAINED = METRICS_ITEMS.map(([k, v]) => `${k} = ${v}`).join(' ') + ' ' + METRICS_NOTE;
export const metricsHelp = () => el('details', { class: 'metrics-help' },
  el('summary', { text: 'What these numbers mean' }),
  el('ul', {}, [...METRICS_ITEMS, KIND_ITEM].map(([k, v]) => el('li', {}, el('b', { text: k }), ` = ${v}`))),
  el('p', { class: 'muted', text: METRICS_NOTE }));
export const NO_HYPOTHESES = 'No hypotheses could be grounded for this goal: no passage in the corpus is relevant enough. '
  + 'Name the target, property or method, or check Library for coverage.';
export const TITLES_ONLY_EMPTY = 'This copy of the corpus has titles only, so hypotheses need a language model '
  + '(see "Connect a local model (Ollama)" in phase0/README.md).';
export const shortfallText = (count, want) => `Only ${count} of ${want} requested could be tied to a passage.`;
export const WEAK_MATCH_REST = ' The corpus may not cover this goal; check ';
export const HYP_OFF_TOPIC_NOTE = 'The best passage contains fewer than 70% of the content words in your goal. '
  + 'These findings may be about something else.';
export const TIED_NOTE = 'Scores are nearly tied; the order is not meaningful.';
export const QUOTED_TYPE = 'Hypotheses from quoted passages';
export const EXTRACTIVE_NOTE = 'Each hypothesis pairs your goal with a sentence copied from a retrieved passage. '
  + 'No model read or combined them; the numbers below are heuristics, not judgements.';
export const DEGRADED_NOTE = 'The configured model produced no usable hypotheses, so these were built from quoted passages instead.';
/* True when every score rounds to the same two decimals (two or more cards). */
export const scoresTied = (hyps) => hyps.length > 1 && hyps.every((h) => isNum(h.score) && num(h.score) === num(hyps[0].score));
/* The notices of one /hypothesize that change how its cards read, as [class, title, ...body]:
   'Ran degraded'; 'Possibly off-topic' when relevance_weak (with the count shortfall in it when
   there is one), else 'Weak match' for a shortfall alone. Counted in the status summary.
   `requested` is the n sent; the server's echo (r.requested) wins when present. */
const libraryLink = () => el('a', { href: '#library', text: 'Library' });
export function hypothesizeWarnings(r, requested) {
  const hyps = Array.isArray(r.hypotheses) ? r.hypotheses : [];
  const want = Number.isInteger(r.requested) ? r.requested : requested;
  const short = hyps.length > 0 && Number.isInteger(want) && hyps.length < want;
  const out = [];
  if (r.degraded) out.push(['warning danger', 'Ran degraded', DEGRADED_NOTE]);
  if (r.relevance_weak && hyps.length) {
    out.push(['warning warn off-topic', OFF_TOPIC_TITLE, HYP_OFF_TOPIC_NOTE + ' ',
      short ? shortfallText(hyps.length, want) + ' ' : null, 'Check ', libraryLink(), ' for coverage.']);
  } else if (short) {
    out.push(['warning warn weak-match', 'Weak match', shortfallText(hyps.length, want), WEAK_MATCH_REST, libraryLink(), ' for coverage.']);
  }
  return out;
}
/* The result of one /hypothesize: the heading (an eyebrow naming how the hypotheses were made, then
   the goal in quotes), the tie note, the warnings (hypothesizeWarnings) and the extractive note,
   the metric definitions and the ranked cards. */
export function hypothesizeResult(r, asked, requested) {
  const hyps = Array.isArray(r.hypotheses) ? r.hypotheses : [];
  const quoted = r.writer === EXTRACTIVE_STUB && hyps.length > 0;
  const notes = hypothesizeWarnings(r, requested).map(([cls, title, ...body]) => el('div', { class: cls }, el('b', { text: title }), ...body));
  if (quoted) notes.push(el('div', { class: 'warning note' }, el('b', { text: 'Copied text, not written by a model' }), EXTRACTIVE_NOTE));
  const empty = r.empty_reason === 'titles_only' ? TITLES_ONLY_EMPTY : NO_HYPOTHESES;
  const none = new Set();
  return el('div', { class: 'stack hyp-result' },
    el('h2', { class: 'result-head', tabindex: -1 }, el('span', { class: 'eyebrow', text: quoted ? QUOTED_TYPE : 'Hypotheses' }),
      el('span', { class: 'echo', text: `“${clipText(r.goal || asked, ECHO_MAX)}”` })),
    scoresTied(hyps) ? el('p', { class: 'muted tied', text: TIED_NOTE }) : null,
    notes.length ? el('div', { class: 'warnings' }, notes) : null,
    hyps.length ? metricsHelp() : null,
    hyps.length ? el('ol', { class: 'hyp-list' }, hyps.map((h, i) => el('li', {}, hypothesisCard(h, none, { rank: i + 1, total: hyps.length }))))
      : emptyBox(empty));
}
export const HYPOTHESIZE_TIMEOUT_MS = 300000;
/* The status line for a finished /hypothesize, read out by the form's live region: the count, and
   ', 1 warning' ('N warnings') when hypothesizeWarnings raised any. */
export const hypothesizeSummary = (count, warnings = 0) => (count ? `${count} ${count === 1 ? 'hypothesis' : 'hypotheses'} ready` : 'No hypotheses')
  + (warnings > 0 ? `, ${warnings} ${warnings === 1 ? 'warning' : 'warnings'}` : '');
export const HYPOTHESIZE_BLURB = 'Untested ideas drawn from the papers. Nothing on this screen is tested; '
  + 'the Research screen tests structured claims against a simulator.';
export const N_LABEL = 'Hypotheses';
export const N_HELP = 'From 1 to 20.';
export const GOAL_MAX = 4000;
export const BACK_NOTE = 'The server is back. Press Generate to send the goal again.';
/* Each goal's words occur in abstracts of the corpus, so each returns hypotheses on a corpus with
   abstracts (on the titles-only copy no goal can, and the screen says so before anything is sent). */
export const GOAL_EXAMPLES = ['Improve protein-ligand binding affinity prediction',
  'Predict blood-brain barrier permeability of small molecules',
  'Speed up Bayesian optimization for materials discovery'];
export const GOAL_LEAD = 'Name a target, property or method. For example:';
export const FILLED = 'Filled in. Press Generate to send.';
export const UNAVAILABLE_HEADING = 'Not available on this copy';
export const UNAVAILABLE_TEXT = 'Hypotheses are built from abstract sentences or by a language model. This copy has titles only.';
export const UNAVAILABLE_STATUS = 'Needs abstracts or a language model.';
export const UNAVAILABLE_ASK = 'Search titles for this goal in Ask';
export const UNAVAILABLE_HOW = 'To generate hypotheses, connect a model (see "Connect a local model (Ollama)" in phase0/README.md) '
  + 'or use a corpus with abstracts (AISCI_CORPUS).';
/* True for a /health that says no hypothesis can be built: no language model and a titles-only
   corpus. */
export const titlesOnlyNoModel = (h) => Boolean(h && h.privacy && h.privacy.llm === 'stub' && h.corpus && h.corpus.titles_only);
/* The panel: what is missing, a button-styled link that opens Ask with the goal typed so far
   (openAsk; just Ask while the goal is empty) and how to get hypotheses, at body size. */
function unavailablePanel(goal) {
  const toAsk = el('a', { href: '#ask', class: 'button', text: UNAVAILABLE_ASK });
  toAsk.addEventListener('click', (e) => {
    const text = String(goal.value || '').trim();
    if (!text) return;                      // the link itself opens Ask
    e.preventDefault();
    openAsk(text);
  });
  return el('div', { class: 'unavailable', id: 'hyp-unavailable', tabindex: -1, role: 'region', 'aria-labelledby': 'hyp-unavailable-h' },
    el('h2', { id: 'hyp-unavailable-h', text: UNAVAILABLE_HEADING }),
    el('p', { text: UNAVAILABLE_TEXT }),
    el('p', { class: 'unavailable-how', text: UNAVAILABLE_HOW }),
    el('p', {}, toAsk));
}
export function renderHypothesize(main) {
  const goal = el('textarea', { name: 'goal', id: 'hyp-goal', required: true, rows: 2, enterkeyhint: 'send',
    placeholder: 'e.g. Improve selectivity of kinase inhibitors without losing potency', 'aria-describedby': 'hypothesize-help' });
  const n = numberInput('n', 5, { min: 1, max: 20, required: true, id: 'hyp-n', inputmode: 'numeric', 'aria-describedby': 'hyp-n-help' });
  const submit = el('button', { type: 'submit', class: 'primary', text: 'Generate' });
  const status = el('span');
  const notice = el('div');                      // the demo-mode notice, or the titles-only panel
  const errSlot = el('div');                     // a failed request; the previous hypotheses stay below it
  const out = el('section', { class: 'section' });   // its first heading is the h2 of the result
  const examples = el('div', { class: 'hyp-examples' }, el('p', { class: 'examples-lead', text: GOAL_LEAD }),
    exampleButtons(goal, GOAL_EXAMPLES, status, FILLED, 'Example goals'));
  const form = el('form', { novalidate: true, class: 'hyp-form' },
    el('label', { class: 'field', for: 'hyp-goal' }, el('span', { text: 'Research goal' }), goal), lengthCounter(goal, GOAL_MAX),
    el('div', { class: 'form-actions ask-actions' }, submit,
      el('label', { class: 'field field-inline', for: 'hyp-n' }, el('span', { text: N_LABEL }), n),
      el('div', { class: 'ask-status' }, status)),
    el('p', { class: 'help' }, el('span', { id: 'hypothesize-help', class: 'kbd-hint', text: ENTER_HINT }), ' ', el('span', { id: 'hyp-n-help', text: N_HELP })));
  const kbdHint = form.querySelector('.kbd-hint');
  submitOnEnter(goal, form);
  /* While /health says no hypothesis can be built (titlesOnlyNoModel), the panel stands in the
     notice's place, the examples are hidden and Generate is aria-disabled: a submit sends nothing
     and points at the panel. Registered before wireForm, so it runs first. */
  let panel = null;
  let reorder = () => {};                        // phoneFormFirst's placement, re-run when the panel comes or goes
  form.addEventListener('submit', (e) => {
    if (!panel) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    status.textContent = UNAVAILABLE_STATUS;
    panel.focus({ preventScroll: true });
    panel.scrollIntoView({ block: 'nearest', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
  });
  const shownInline = (msg) => [...form.querySelectorAll('[aria-invalid]')].some((x) => {
    const id = x.dataset && x.dataset.errorId;
    const m = id ? document.getElementById(id) : null;
    return m && m.textContent === msg;
  });
  let unreachableShown = false;
  let lastError = null;
  form.addEventListener('apierror', (e) => {
    if (shownInline(e.detail)) return;
    errSlot.replaceChildren(...[requestErrorBox(e.detail, lastError), out.childNodes.length ? el('p', { class: 'muted', text: PREVIOUS_NOTE }) : null].filter(Boolean));
    unreachableShown = e.detail === UNREACHABLE;
  });
  form.addEventListener('invalid', () => errSlot.replaceChildren(), true);
  goal.addEventListener('input', () => {
    if (errSlot.querySelector('.error')) { errSlot.replaceChildren(); unreachableShown = false; }
  });
  document.addEventListener('api:reachable', () => {
    if (!unreachableShown || !errSlot.isConnected) return;
    unreachableShown = false;
    errSlot.replaceChildren(el('p', { class: 'muted', text: BACK_NOTE }));
  });
  wireForm(form, submit, status, async (fd, { signal }) => {
    errSlot.replaceChildren();
    unreachableShown = false;
    lastError = null;
    const asked = requiredText(fd, 'goal', { empty: 'Enter a research goal.', max: GOAL_MAX, noun: 'goal' }, goal);
    const want = wholeNumber(fd, 'n', N_LABEL, 1, 20, n);
    let r;
    try {
      r = await api('/hypothesize', { goal: asked, n: want }, { signal });
    } catch (err) {
      lastError = err;
      throw err;
    }
    out.replaceChildren(hypothesizeResult(r, asked, want));
    revealResult(out.querySelector('h2'));
    return hypothesizeSummary(Array.isArray(r.hypotheses) ? r.hypotheses.length : 0, hypothesizeWarnings(r, want).length);
  }, { result: out, timeoutMs: HYPOTHESIZE_TIMEOUT_MS });
  /* The notice follows /health: the titles-only panel while no hypothesis can be built (until a
     /health reports a model or abstracts), else the demo-mode notice while privacy.llm is 'stub',
     until dismissed for this tab. A failed /health (detail null) changes nothing. */
  const sync = (h) => {
    if (!h) return;
    if (titlesOnlyNoModel(h)) {
      if (panel) return;
      panel = unavailablePanel(goal);
      notice.replaceChildren(panel);
      examples.hidden = true;
      kbdHint.hidden = true;
      submit.setAttribute('aria-disabled', 'true');
      submit.setAttribute('aria-describedby', 'hyp-unavailable');
      reorder();
      return;
    }
    if (panel) {
      panel = null;
      notice.replaceChildren();
      examples.hidden = false;
      kbdHint.hidden = false;
      submit.removeAttribute('aria-disabled');
      submit.removeAttribute('aria-describedby');
      if (status.textContent === UNAVAILABLE_STATUS) status.textContent = '';
      reorder();
    }
    if (notice.contains(document.activeElement)) return;       // keep the notice the user is on
    notice.replaceChildren(...[demoModeNotice(h.privacy, { screen: 'hypothesize', titlesOnly: false })].filter(Boolean));
  };
  sync(lastHealth());
  document.addEventListener('health:update', (e) => sync(e.detail));
  main.append(screenHead('Hypothesize', HYPOTHESIZE_BLURB), phoneFormFirst(el('div', { class: 'stack hyp-top' }, notice, examples, form), form,
    { when: () => !panel, onPlace: (fn) => { reorder = fn; } }), errSlot, out);
  return goal;
}
