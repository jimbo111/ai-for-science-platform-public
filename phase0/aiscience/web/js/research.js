/* Research screen: the job form, the domain list, the current run and the past-jobs list.

   Form, in order: the goal (with what it is used for), the 'Domains to test' fieldset (one
   selectable card per domain), one settings grid (Rounds, False discovery rate q and the
   literature checkbox, each with its help line), the Budget disclosure and the action row (Start
   research, the status line, the key hint). The form has novalidate: the submit handler checks
   every field with the bounds the server uses (POST /research) and shows every error at once,
   inline under its field (forms.js setFieldError; 'Tick at least one domain.' under the legend
   of the fieldset), opens the Budget disclosure when a field in it is wrong, focuses the first
   invalid field and writes 'Fix N fields above.' to the status line. An empty or out-of-range
   field is an error, never a silent default. A 422 from the server is put on the field it names
   the same way, with a message that uses the field's short name (LABELS).

   renderResearch returns { focus, refresh, open } for the router (app.js):
   - refresh() re-fetches /domains (keeping the user's ticks by name) and the past-jobs list. While
     the last /domains load has failed, submitting is blocked and the load is retried every 5 s (a
     submit while the first load is still pending goes through).
   - open(id) shows job `id` (the route '#research/<id>'), after checking that /jobs lists it (an
     unknown id gets a message, not a poll of a 404); open('') keeps the job showing. On first
     mount with no id the newest unfinished job (queued, running or cancelling) is shown, and the
     address is left alone; since the form comes first, a one-line notice at the top of the
     screen says so ('A run is in progress: round 2 of 5.') with 'Show it', which reveals the
     card the way Open does. The notice follows the job's polls and goes when the job ends or
     another job takes the card.
   Opening a job from the list, submitting one or a deep link rewrites the address to
   '#research/<id>' (history.replaceState, so no route change) while Research is on screen, and
   scrolls the job card to the top of the viewport and focuses it (the form stays open).

   Past jobs is a list (ul.jobs): the badge, the goal (two lines at most on screen; the whole goal
   is in the DOM and in the title) with a line of settings and the start time, and Open / Re-run.
   The job on the card is marked aria-current. The list re-fetches every 5 s while any listed job
   is unfinished (and 5 s after a failed fetch) and re-renders only when a row changed.
   'Re-run' fills the form from the job's parameters without submitting; the document event
   'research:rerun' (detail: { params }) does the same.

   The current job is polled until its status is terminal (done, error, interrupted or
   cancelled). When a watched job that was seen unfinished (or was submitted from this page)
   finishes, it raises the document event 'app:refresh' (detail: 'knowledge') so the router
   re-fetches that screen; if Research is not on screen the page title is prefixed with
   '(run finished) ' (for every terminal status) until Research is shown again. A card that
   another job's card or a 'no such job' message replaces is destroyed first (its research-loop
   animation stops).

   The first-run text of Past jobs ('No research jobs yet. …', shown when the ledger is empty too)
   carries the empty-ledger animation (results.js animOnce: it plays once per page session); the
   other empty and error texts carry none. */
import { el, int, isNum, toMs, errorBox, emptyBox, pendingText, screenHead, section, numberInput, dropAnims, prefersReducedMotion, oracleChip } from './dom.js';
import { api } from './api.js';
import { wireForm, submitOnEnter, setFieldError, clearFieldErrors } from './forms.js';
import { LIVE, TERMINAL, jobView, pollJob, jobBadge } from './jobs.js';
import { animOnce } from './results.js';

export const LIST_POLL_MS = 5000;
export const DOMAINS_RETRY_MS = 5000;
export const REVEAL_MS = 10000;
export const DOMAINS_FAILED = 'Domains could not be loaded; retrying…';
const DONE_PREFIX = '(run finished) ';

/* Field names of POST /research and the short names labels and messages use for them. The form
   shows these as the field labels (with the allowed range after Rounds, q and the budget fields),
   except budget_seconds, whose label (SECONDS_LABEL) also says when the limit is checked. */
export const LABELS = { goal: 'Research goal', rounds: 'Rounds', q: 'False discovery rate q', domains: 'Domains to test',
  literature: 'Also propose hypotheses from the papers', budget_evaluations: 'Oracle evaluations', budget_seconds: 'Seconds' };
/* The bounds the client checks, as the server does (ResearchReq; the client asks for a whole
   number of seconds and q in [0.001, 0.5], inside the server's limits). */
export const BOUNDS = { rounds: [1, 20], q: [0.001, 0.5], budget_evaluations: [1, 200000], budget_seconds: [1, 7200] };
export const Q_HELP = 'Target share of false positives among promoted claims (0.1 = about 10%). Applies to every claim tested in this data directory.';
export const RESEARCH_BLURB = "Proposes hypotheses, tests them on each domain's oracle, and keeps only results that pass a "
  + 'false-discovery check and repeat on held-out seeds. A run can take minutes with a real oracle.';
export const GOAL_MAX = 4000;
/* The time budget is checked between oracle batches (ResearchProgram.run), so one batch can run past it. */
export const SECONDS_LABEL = 'Time budget (seconds; checked between oracle batches)';
/* What the goal does: program.run uses it for the safety screen and hands it to the literature
   proposer; the domain generators propose from their candidates and objectives without it. */
export const GOAL_HELP = 'Used for the safety screen and to pick papers for literature proposals. '
  + 'It does not choose what is tested; the ticked domains do.';
/* Under the Domains legend: what the oracle tests (each domain generator tests its first objective). */
export const DOMAINS_HELP = "The oracle tests each ticked domain's candidates on its fixed objective.";
/* k_per_round (research() in app.py, default 8; the API does not change it) caps each round's screening batch over all selected domains. */
export const ROUNDS_HELP = 'Each round tests up to 8 hypotheses across all ticked domains.';
export const LIT_HELP = 'Adds hypotheses derived from the papers. Ones that cannot be turned into an oracle test are listed as untestable.';
/* Ctrl+Enter and Cmd+Enter start the run too (forms.js submitOnEnter); the hint names the two keys
   most people need. styles.css hides it on touch screens (pointer: coarse). */
export const RESEARCH_ENTER_HINT = 'Enter starts · Shift+Enter adds a line';
export const JOBS_EMPTY = 'No research jobs yet. Fill in a goal above and start a run.';
export const DOMAINS_REQUIRED = 'Tick at least one domain.';
export const fixFields = (n) => `Fix ${int(n)} field${n === 1 ? '' : 's'} above.`;
/* The notice at the top of the screen while the job found live on mount runs. */
export function liveRunText(job) {
  const p = job && job.progress && typeof job.progress === 'object' ? job.progress : null;
  if (job && job.status === 'queued') return 'A run is queued.';
  if (job && job.status === 'cancelling') return 'A run is stopping.';
  if (p && isNum(p.round) && isNum(p.rounds) && p.rounds > 0) return `A run is in progress: round ${int(p.round)} of ${int(p.rounds)}.`;
  return 'A run is in progress.';
}

/* One line for a job's parameters: '3 rounds · q 0.1 · chemistry, biology · literature'. */
export function jobSettings(p) {
  if (!p || typeof p !== 'object') return '—';
  const parts = [];
  if (isNum(p.rounds)) parts.push(`${p.rounds} round${p.rounds === 1 ? '' : 's'}`);
  if (isNum(p.q)) parts.push(`q ${p.q}`);
  parts.push(Array.isArray(p.domains) && p.domains.length ? p.domains.join(', ') : 'all domains');
  if (p.literature) parts.push('literature');
  return parts.join(' · ');
}
/* A job's start time as 'YYYY-MM-DD HH:MM' in local time (the ledger's form); '' without one. */
export function jobDate(t) {
  const ms = toMs(t);
  if (!ms) return '';
  const d = new Date(ms);
  if (isNaN(d.getTime())) return '';
  const two = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`;
}
/* The Budget summary line: 'Budget: 2,000 evaluations, 600 s'. */
export function budgetSummary(evaluations, seconds) {
  const fmt = (v) => { const n = String(v ?? '').trim() === '' ? NaN : Number(v); return isNum(n) ? n.toLocaleString() : '—'; };
  return `Budget: ${fmt(evaluations)} evaluations, ${fmt(seconds)} s`;
}
const fmtLimit = (s) => { const n = Number(s); return isNum(n) ? n.toLocaleString('en-US') : s; };
/* The messages of the client-side checks, by field. */
export const FIELD_MESSAGES = {
  goal_empty: 'Enter a research goal.',
  rounds: `Rounds must be a whole number from ${fmtLimit(BOUNDS.rounds[0])} to ${fmtLimit(BOUNDS.rounds[1])}.`,
  q: `Enter q between ${BOUNDS.q[0]} and ${BOUNDS.q[1]}.`,
  budget_evaluations: `Oracle evaluations must be a whole number from ${fmtLimit(BOUNDS.budget_evaluations[0])} to ${fmtLimit(BOUNDS.budget_evaluations[1])}.`,
  budget_seconds: `The time budget must be a whole number of seconds from ${fmtLimit(BOUNDS.budget_seconds[0])} to ${fmtLimit(BOUNDS.budget_seconds[1])}.`,
};
const goalTooLong = (n) => `The goal is ${n.toLocaleString('en-US')} characters long; the limit is ${GOAL_MAX.toLocaleString('en-US')}. Shorten it and try again.`;
/* The request body from the form's values, or the errors: { body, errors: [{ name, message }] }
   in form order (goal, domains, rounds, q, evaluations, seconds). `domains` is the ticked names
   and `all` the number of domain boxes (0 while none are listed: the server default is used). */
export function readForm(fd, domains = [], all = 0) {
  const errors = [];
  const body = {};
  const goal = String(fd.get('goal') ?? '').trim();
  if (!goal) errors.push({ name: 'goal', message: FIELD_MESSAGES.goal_empty });
  else if (goal.length > GOAL_MAX) errors.push({ name: 'goal', message: goalTooLong(goal.length) });
  else body.goal = goal;
  if (all && domains.length === 0) errors.push({ name: 'domains', message: DOMAINS_REQUIRED });
  const number = (name, whole) => {
    const raw = String(fd.get(name) ?? '').trim();
    const v = Number(raw);
    const [lo, hi] = BOUNDS[name];
    if (raw === '' || !isNum(v) || (whole && !Number.isInteger(v)) || v < lo || v > hi) errors.push({ name, message: FIELD_MESSAGES[name] });
    else body[name] = v;
  };
  number('rounds', true);
  number('q', false);
  number('budget_evaluations', true);
  number('budget_seconds', true);
  if (all && domains.length && domains.length < all) body.domains = domains;
  return { body, errors };
}
/* The first field a 422 message names and a message that uses its label instead of the field
   name. api.js renders a 422 detail as '<field>: <message>; <field>: <message>'. Returns null
   when the message names no field of the form. */
export function fieldError(message) {
  const first = String(message || '').split('; ')[0];
  const m = /^([A-Za-z_]+)(?:\.[^:]*)?: (.*)$/.exec(first);
  if (!m || !Object.hasOwn(LABELS, m[1])) return null;
  const [, name, msg] = m;
  const label = LABELS[name];
  let r;
  let text;
  if ((r = /less than or equal to (\S+)/.exec(msg))) text = `${label} must be at most ${fmtLimit(r[1])}`;
  else if ((r = /greater than or equal to (\S+)/.exec(msg))) text = `${label} must be at least ${fmtLimit(r[1])}`;
  else if ((r = /greater than (\S+)/.exec(msg))) text = `${label} must be more than ${fmtLimit(r[1])}`;
  else if ((r = /less than (\S+)/.exec(msg))) text = `${label} must be less than ${fmtLimit(r[1])}`;
  else if (/valid integer/.test(msg)) text = `${label} must be a whole number`;
  else if (/^Field required/.test(msg) || /at least 1 character/.test(msg)) text = `${label} is required`;
  else text = `${label}: ${msg}`;
  return { name, text };
}
const sameRows = (rows) => JSON.stringify(rows.map((j) => [j.id, j.status, j.created, j.params]));

export function renderResearch(main) {
  let stopPolling = null;
  let shownId = '';
  let watched = null;             // { id, update, sawLive, terminal } for the job on the card
  let shownView = null;           // the jobView on the card, destroyed before it is replaced
  let submittedId = '';           // the status line says 'Submitted job <id>' until it ends
  let doneElsewhere = false;      // a watched job finished while another screen was showing
  const goal = el('textarea', { name: 'goal', id: 'research-goal', required: true, rows: 2, enterkeyhint: 'send',
    'aria-describedby': 'research-goal-help research-enter-hint',
    placeholder: 'e.g. Find candidates with high predicted drug-likeness and low synthetic cost' });
  const rounds = numberInput('rounds', 3, { id: 'research-rounds', min: 1, max: 20, required: true, inputmode: 'numeric', 'aria-describedby': 'research-rounds-help' });
  const q = numberInput('q', 0.1, { id: 'research-q', min: 0.001, max: 0.5, step: 'any', required: true, inputmode: 'decimal', 'aria-describedby': 'research-q-help' });
  const evals = numberInput('budget_evaluations', 2000, { id: 'research-budget_evaluations', min: 1, max: 200000, required: true, inputmode: 'numeric' });
  const secs = numberInput('budget_seconds', 600, { id: 'research-budget_seconds', min: 1, max: 7200, required: true, inputmode: 'numeric' });
  const lit = el('input', { type: 'checkbox', name: 'literature', 'aria-describedby': 'research-literature-help' });
  const domainsBox = el('div', { class: 'checks domain-checks' }, pendingText('Loading domains…'));
  const submit = el('button', { type: 'submit', class: 'primary', text: 'Start research' });
  const status = el('span');
  const submitError = el('div', { class: 'research-error' });   // a rejected submission; the job card below stays
  const current = el('div');
  const liveNoteText = el('span');
  const liveNote = el('div', { class: 'warning note research-live-note', hidden: true }, liveNoteText, ' ',
    el('button', { type: 'button', class: 'link', text: 'Show it', onclick: () => { if (watched) revealCard(watched.card); } }));
  let noteFor = '';                // the job the notice is about ('' while it is hidden)
  const syncNote = (job) => {
    if (!noteFor || !job || job.id !== noteFor) return;
    if (LIVE.has(job.status)) { liveNoteText.textContent = liveRunText(job); liveNote.hidden = false; return; }
    hideNote();
  };
  const hideNote = () => { noteFor = ''; liveNote.hidden = true; };
  const currentSection = section('Current run', current);
  currentSection.hidden = true;               // shown with the first job
  const past = el('div', {}, pendingText('Loading jobs…'));
  const budgetLine = el('summary', { text: budgetSummary(evals.value, secs.value) });
  // A field label with the allowed range after the name, in the help colour.
  const label = (input, name, range) => el('label', { class: 'field' }, el('span', {}, name, range ? el('span', { class: 'range', text: ` (${range})` }) : null), input);
  const budget = el('details', { class: 'details-box' }, budgetLine, el('div', { class: 'row row-top' },
    label(evals, LABELS.budget_evaluations, '1 to 200,000'), label(secs, SECONDS_LABEL, '1 to 7,200')));
  // Each help line sits directly under its own field.
  const helped = (fieldNode, id, text) => el('div', { class: 'field-help' }, fieldNode, el('p', { class: 'help', id, text }));
  const domainsHelp = el('p', { class: 'help', id: 'research-domains-help', text: DOMAINS_HELP });
  const domainsSet = el('fieldset', { class: 'field domains-field', 'aria-describedby': 'research-domains-help' },
    el('legend', { text: LABELS.domains }), domainsHelp, domainsBox);
  const form = el('form', { class: 'research-form', novalidate: true },
    el('div', { class: 'field-help' }, label(goal, LABELS.goal), el('p', { class: 'help', id: 'research-goal-help', text: GOAL_HELP })),
    domainsSet,
    el('div', { class: 'row row-top research-settings' },
      helped(label(rounds, LABELS.rounds, '1 to 20'), 'research-rounds-help', ROUNDS_HELP),
      helped(label(q, LABELS.q, '0.001 to 0.5'), 'research-q-help', Q_HELP),
      el('div', { class: 'field-help' }, el('span', { class: 'field-title', 'aria-hidden': 'true', text: 'Literature' }),
        el('label', { class: 'field field-inline' }, lit, LABELS.literature),
        el('p', { class: 'help', id: 'research-literature-help', text: LIT_HELP }))),
    budget,
    el('div', { class: 'form-actions' }, submit, status, el('span', { class: 'help enter-hint', id: 'research-enter-hint', text: RESEARCH_ENTER_HINT })));
  submitOnEnter(goal, form);
  form.addEventListener('apierror', (e) => submitError.replaceChildren(errorBox(e.detail)));
  const syncBudget = () => { budgetLine.textContent = budgetSummary(evals.value, secs.value); };
  evals.addEventListener('input', syncBudget);
  secs.addEventListener('input', syncBudget);

  // ---------- inline errors ----------
  // The domains message sits under the legend's help line and is tied to the fieldset; the next
  // change of a tick clears it.
  let domainsMsg = null;
  const clearDomainsError = () => {
    if (!domainsMsg) return;
    domainsMsg.remove();
    domainsMsg = null;
    domainsSet.setAttribute('aria-describedby', 'research-domains-help');
  };
  const setDomainsError = (message) => {
    clearDomainsError();
    domainsMsg = el('p', { class: 'field-error', id: 'research-domains-error', text: message });
    domainsHelp.after(domainsMsg);
    domainsSet.setAttribute('aria-describedby', 'research-domains-help research-domains-error');
    return domainsMsg;
  };
  const inputOf = (name) => form.querySelector(`[name="${name}"]`);
  /* Shows the errors ([{name, message}]) under their fields, opens the Budget disclosure when it
     holds one, focuses the first and returns the status text 'Fix N fields above.'. */
  const showErrors = (errors) => {
    clearFieldErrors(form);
    clearDomainsError();
    let first = null;
    for (const { name, message } of errors) {
      if (name === 'domains') {
        setDomainsError(message);
        first = first || domainsBox.querySelector('input[name=domains]');
        continue;
      }
      const input = inputOf(name);
      if (!input) continue;
      const d = input.closest('details');
      if (d && !d.open) d.open = true;   // a closed details hides the field and its message
      setFieldError(input, message);
      first = first || input;
    }
    if (first) first.focus();
    return fixFields(errors.length);
  };
  const tickedNames = () => [...domainsBox.querySelectorAll('input[name=domains]')].filter((b) => b.checked).map((b) => b.value);
  const domainCount = () => domainsBox.querySelectorAll('input[name=domains]').length;
  // Checked before wireForm's own submit listener (registered after this one): a form with errors
  // sends nothing and shows no progress. A submit while a request runs is left to wireForm (its
  // busy message).
  form.addEventListener('submit', (e) => {
    if (form.dataset.busy) return;
    const { errors } = readForm(new FormData(form), tickedNames(), domainCount());
    if (!errors.length) { clearFieldErrors(form); clearDomainsError(); return; }
    e.preventDefault();
    e.stopImmediatePropagation();
    submitError.replaceChildren();
    status.textContent = showErrors(errors);
  });

  // ---------- domains: ticks are kept by name across reloads ----------
  const ticks = new Map();
  let tickDefault = true;          // a domain with no tick of its own (all on, or a re-run's list)
  let domainsError = '';           // set while the last load failed; submitting is blocked
  let domainsKey = null;
  let domainsLoading = null;
  let domainsRetry = null;
  domainsBox.addEventListener('change', (e) => {
    if (e.target && e.target.name === 'domains') { ticks.set(e.target.value, e.target.checked); clearDomainsError(); }
  });
  const ticked = (name) => (ticks.has(name) ? ticks.get(name) : tickDefault);
  /* One domain as a selectable card: the checkbox, then the name with the oracle chip (dom.js
     oracleChip, the one oracle label every screen uses; the warn chip for the placeholder
     oracle), the description and the facts (the tested objective, the candidate count). The
     checkbox is named by the domain name alone and described by the rest; the oracle's long
     label is read with it from a visually hidden span. */
  const domainRow = (d, i) => {
    const name = String(d.name);
    const box = el('input', { type: 'checkbox', name: 'domains', value: name, checked: ticked(name) });
    const base = `research-domain-${i}`;
    // The domain generator tests the first objective (app.py builds it with d.objectives[0]).
    const nObj = Array.isArray(d.objectives) ? d.objectives.length : 0;
    const facts = [nObj && `tested objective: ${d.objectives[0]}${nObj > 1 ? ` (first of ${nObj})` : ''}`,
      isNum(d.candidates) && `${int(d.candidates)} candidates`].filter(Boolean).join(' · ');
    const oracle = d.oracle_kind || d.oracle
      ? oracleChip({ kind: d.oracle_kind ? String(d.oracle_kind) : '', name: d.oracle ? String(d.oracle) : '',
        label: d.oracle_label ? String(d.oracle_label) : '' })
      : null;
    const described = [];
    const part = (cls, suffix, text) => {
      if (!text) return null;
      described.push(`${base}-${suffix}`);
      return el('span', { class: cls, id: `${base}-${suffix}`, text });
    };
    const desc = part('domain-desc', 'desc', d.description ? String(d.description) : '');
    const factsNode = part('domain-facts', 'facts', facts);
    const label = part('sr-only', 'oracle', d.oracle_label ? `Oracle: ${d.oracle_label}` : '');
    box.setAttribute('aria-labelledby', `${base}-name`);
    if (described.length) box.setAttribute('aria-describedby', described.join(' '));
    return el('label', { class: 'card domain-option' }, box,
      el('span', { class: 'domain-text' },
        el('span', { class: 'domain-head' }, el('span', { class: 'domain-name', id: `${base}-name`, text: name }), oracle),
        desc, factsNode, label));
  };
  const loadDomains = () => {
    if (domainsLoading) return domainsLoading;
    clearTimeout(domainsRetry);
    domainsLoading = api('/domains').then((ds) => {
      const list = (Array.isArray(ds) ? ds : []).filter((d) => d && d.name != null);
      domainsError = '';
      const key = JSON.stringify(list);
      if (key === domainsKey) return;
      domainsKey = key;
      domainsBox.replaceChildren(...(list.length ? list.map(domainRow)
        : [el('span', { class: 'muted', text: 'No domains registered; the server default will be used.' })]));
    }).catch((err) => {
      domainsError = err.message || 'request failed';
      domainsKey = null;
      domainsBox.replaceChildren(errorBox(`${DOMAINS_FAILED} (${domainsError})`));
      domainsRetry = setTimeout(loadDomains, DOMAINS_RETRY_MS);
    }).finally(() => { domainsLoading = null; });
    return domainsLoading;
  };
  const setDomainTicks = (names) => {
    ticks.clear();
    tickDefault = !Array.isArray(names);
    if (Array.isArray(names)) for (const n of names) ticks.set(String(n), true);
    for (const b of domainsBox.querySelectorAll('input[name=domains]')) b.checked = ticked(b.value);
  };

  // ---------- re-run: fill the form from a job's parameters (never submits) ----------
  const fill = (params) => {
    if (!params || typeof params !== 'object') return;
    if (typeof params.goal === 'string') goal.value = params.goal;
    for (const [input, key] of [[rounds, 'rounds'], [q, 'q'], [evals, 'budget_evaluations'], [secs, 'budget_seconds']]) {
      if (isNum(params[key])) input.value = String(params[key]);
    }
    clearFieldErrors(form);
    clearDomainsError();
    lit.checked = Boolean(params.literature);
    setDomainTicks(params.domains);
    syncBudget();
    const known = new Set([...domainsBox.querySelectorAll('input[name=domains]')].map((b) => b.value));
    const missing = Array.isArray(params.domains) && known.size ? params.domains.filter((n) => !known.has(String(n))) : [];
    if (!form.dataset.busy) {
      status.textContent = 'Form filled from an earlier run; review it and start.'
        + (missing.length ? ` Not available on this server: ${missing.join(', ')}.` : '');
      submittedId = '';
    }
    goal.focus();
  };
  document.addEventListener('research:rerun', (e) => fill(e.detail && e.detail.params));

  // ---------- the current run ----------
  const onResearch = () => !main.hidden;
  const watch = () => {
    if (stopPolling) stopPolling();
    const w = watched;
    stopPolling = pollJob(w.id, (job, meta) => {
      if (watched !== w) return;
      const changed = job.status !== w.status;
      w.status = job.status;
      w.update(job, meta);
      syncNote(job);
      // The card was empty when it was revealed (the page may have been too short to bring it to
      // the top): reveal it again once filled, and again when its status changes within
      // REVEAL_MS (a short run finishes during the scroll and its result makes the page long
      // enough), unless focus has moved on.
      if (w.reveal) {
        w.reveal = false;
        if (document.activeElement === w.card) revealCard(w.card);
      } else if (changed && w.revealUntil && Date.now() < w.revealUntil && document.activeElement === w.card) {
        revealCard(w.card);
      }
      if (LIVE.has(job.status)) { w.sawLive = true; return; }
      if (!TERMINAL.has(job.status)) return;
      // pollJob stops by itself on every terminal status; stopping here as well is harmless.
      if (stopPolling && watched === w) { stopPolling(); stopPolling = null; }
      if (w.terminal) return;
      w.terminal = true;
      if (submittedId === w.id && status.textContent === `Submitted job ${w.id}`) status.textContent = '';
      if (submittedId === w.id) submittedId = '';
      loadJobs();
      if (!w.sawLive) return;          // opened after it ended: nothing changed on the server just now
      if (job.status === 'done') document.dispatchEvent(new CustomEvent('app:refresh', { detail: 'knowledge' }));   // ledger and KG just changed
      if (!onResearch()) {
        doneElsewhere = true;
        if (!document.title.startsWith(DONE_PREFIX)) document.title = DONE_PREFIX + document.title;
      }
    });
  };
  // live: the job was just submitted from this page, so it counts as unfinished from the start
  // (a first poll that already says 'done' is still news).
  const dropView = () => {
    if (shownView) shownView.destroy();
    shownView = null;
  };
  /* reveal: scroll the card to the top of the viewport (smooth unless reduced motion is asked
     for) and focus it without a second scroll; once more after the first poll fills it. */
  const revealCard = (card) => {
    if (typeof card.scrollIntoView === 'function') card.scrollIntoView({ block: 'start', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
    card.focus({ preventScroll: true });
  };
  const showJob = (id, { reveal = false, address = true, live = false } = {}) => {
    const view = jobView({ live });
    view.card.setAttribute('tabindex', '-1');
    currentSection.hidden = false;
    dropView();
    if (noteFor !== id) hideNote();
    shownView = view;
    current.replaceChildren(view.card);
    shownId = id;
    watched = { id, update: view.update, card: view.card, reveal, revealUntil: reveal ? Date.now() + REVEAL_MS : 0,
      status: null, sawLive: live, terminal: false };
    watch();
    if (address && onResearch()) history.replaceState(history.state, '', '#research/' + encodeURIComponent(id));
    markCurrent();
    if (reveal) revealCard(view.card);
  };
  const notFound = (id) => {
    if (stopPolling) stopPolling();
    stopPolling = null;
    watched = null;
    hideNote();
    shownId = id;
    currentSection.hidden = false;
    dropView();
    current.replaceChildren(emptyBox(`This server has no research job ${id}. Finished jobs are kept for a while and then dropped; results stay in Knowledge.`));
    markCurrent();
  };

  // ---------- past jobs ----------
  let listKey = null;
  let listTimer = null;
  let jobsLoading = null;
  let firstList = true;
  /* One past job: the badge; the goal (clamped to two lines on screen, whole in the DOM and the
     title) over a line of settings and the start time; Open and Re-run. */
  const jobRow = (j) => {
    const g = (j.params && typeof j.params.goal === 'string' && j.params.goal.trim()) || '—';
    const goalId = `research-job-${String(j.id).replace(/[^\w-]/g, '_')}-goal`;
    const settings = jobSettings(j.params);
    const date = jobDate(j.created);
    const meta = settings !== '—' || date ? [settings !== '—' ? settings : null, settings !== '—' && date ? ' · ' : null,
      date ? el('span', { class: 'nowrap', text: date }) : null] : null;
    return el('li', { class: 'job-row', 'data-job': j.id },
      jobBadge(j),
      el('div', { class: 'job-main' }, el('p', { class: 'job-goal clamp-2', id: goalId, title: g, text: g }),
        meta ? el('p', { class: 'job-meta' }, meta) : null),
      el('span', { class: 'job-row-actions' },
        el('button', { type: 'button', class: 'link', 'data-job': j.id, 'data-action': 'open', text: 'Open', 'aria-describedby': goalId,
          onclick: () => showJob(j.id, { reveal: true }) }),
        el('button', { type: 'button', class: 'link', 'data-job': j.id, 'data-action': 're-run', text: 'Re-run',
          title: 'Fill the form with these settings', 'aria-label': 'Re-run with these settings', onclick: () => fill(j.params) })));
  };
  /* The row of the job on the card carries aria-current="true". */
  const markCurrent = () => {
    for (const li of past.querySelectorAll('li.job-row')) {
      if (li.dataset.job === shownId) li.setAttribute('aria-current', 'true'); else li.removeAttribute('aria-current');
    }
  };
  const renderRows = async (rows) => {
    const active = document.activeElement;
    const had = active && past.contains(active) && active.dataset ? { job: active.dataset.job, action: active.dataset.action } : null;
    if (!rows.length) {
      let ledgerTotal = 0;
      try {
        const l = await api('/ledger');
        ledgerTotal = (l && l.counts && Number(l.counts.total)) || (l && Array.isArray(l.entries) ? l.entries.length : 0);
      } catch (_) { /* the plain empty text is still true */ }
      dropAnims(past);
      past.replaceChildren(ledgerTotal > 0
        ? emptyBox('No research jobs on this server yet. Results already in the ledger (from earlier runs or the CLI) are in Knowledge.')
        : emptyBox(JOBS_EMPTY, (host) => animOnce(host, 'empty-ledger')));
      return;
    }
    dropAnims(past);
    past.replaceChildren(el('ul', { class: 'jobs', 'aria-label': 'Past research jobs' }, rows.map(jobRow)));
    markCurrent();
    if (had) {
      const again = [...past.querySelectorAll('button')].find((b) => b.dataset.job === had.job && b.dataset.action === had.action);
      if (again) again.focus();
    }
  };
  // Resolves with the research rows, or null when /jobs failed.
  const loadJobs = () => {
    if (jobsLoading) return jobsLoading;
    clearTimeout(listTimer);
    listTimer = null;
    jobsLoading = (async () => {
      let rows = null;
      try {
        const jobs = await api('/jobs');
        rows = (Array.isArray(jobs) ? jobs : []).filter((j) => j && (!j.kind || j.kind === 'research'));
      } catch (err) {
        listKey = null;
        dropAnims(past);
        past.replaceChildren(errorBox(err.message));
        listTimer = setTimeout(loadJobs, LIST_POLL_MS);   // one failed fetch does not end the refresh
        return null;
      }
      const key = sameRows(rows);
      if (key !== listKey) { listKey = key; await renderRows(rows); }
      if (rows.some((j) => LIVE.has(j.status))) listTimer = setTimeout(loadJobs, LIST_POLL_MS);
      return rows;
    })().finally(() => { jobsLoading = null; });
    return jobsLoading;
  };

  wireForm(form, submit, status, async (fd, { signal }) => {
    submitError.replaceChildren();
    if (domainsError) throw new Error(DOMAINS_FAILED);
    const { body, errors } = readForm(fd, tickedNames(), domainCount());
    if (errors.length) return showErrors(errors);   // the check before wireForm stops these first
    body.literature = lit.checked;            // explicit either way; the server's default is false
    let r;
    try {
      r = await api('/research', body, { signal });
    } catch (err) {
      // A 422 that names a field of the form goes under that field, like the checks above.
      const f = err && err.status === 422 ? fieldError(err.message) : null;
      if (!f || (f.name !== 'domains' && !inputOf(f.name))) throw err;
      return showErrors([{ name: f.name, message: `${f.text}.` }]);
    }
    submittedId = r.job_id;
    showJob(r.job_id, { live: true, reveal: true });
    loadJobs();
    return `Submitted job ${r.job_id}`;
  });

  // A job that finished while hidden is out of date when the tab comes back: poll now.
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState !== 'visible') return;
    if (watched && !watched.terminal) watch();
    loadJobs();
  });
  // The router resets the title on every navigation; keep the '(done) ' prefix until Research shows.
  window.addEventListener('hashchange', () => {
    if (doneElsewhere && !onResearch() && !document.title.startsWith(DONE_PREFIX)) document.title = DONE_PREFIX + document.title;
  });

  const refresh = () => {
    if (onResearch()) {
      doneElsewhere = false;
      if (document.title.startsWith(DONE_PREFIX)) document.title = document.title.slice(DONE_PREFIX.length);
    }
    loadDomains();
    loadJobs();
  };
  let pendingOpen = null;
  const open = (arg) => {
    const id = String(arg || '');
    if (!id || id === shownId) return;     // '#research' keeps the job showing
    pendingOpen = id;
    // Look the id up in the job list first: an unknown id is said here instead of polling a 404.
    loadJobs().then((rows) => {
      if (pendingOpen !== id) return;
      pendingOpen = null;
      if (rows && !rows.some((j) => j.id === id)) notFound(id);
      else showJob(id, { reveal: true });
    });
  };

  main.append(screenHead('Research', RESEARCH_BLURB), liveNote,
    form, submitError, currentSection, section('Past jobs', past));
  loadDomains();
  // First mount without '#research/<id>': show the newest unfinished job, if any.
  loadJobs().then((rows) => {
    if (!firstList) return;
    firstList = false;
    if (shownId || pendingOpen || !rows) return;
    const live = rows.find((j) => LIVE.has(j.status));
    if (!live) return;
    noteFor = live.id;
    syncNote(live);
    showJob(live.id, { address: false });   // the address stays '#research'
  });
  return { focus: goal, refresh, open };
}
