/* Research screen: the job form, the domain list, the current run and the past-jobs list.

   Form: every number is required and bounded like the server (POST /research); an empty or
   out-of-range field is a validation error, never a silent default. A field inside the closed
   Budget details opens it when the browser reports it invalid. A 422 from the server is put on
   the field it names, with a message that uses the field's short name (LABELS). Help text under
   the goal says what the goal does and does not choose; under Rounds, how much a round tests.

   renderResearch returns { focus, refresh, open } for the router (app.js):
   - refresh() re-fetches /domains (keeping the user's ticks by name) and the past-jobs list. While
     the last /domains load has failed, submitting is blocked and the load is retried every 5 s (a
     submit while the first load is still pending goes through).
   - open(id) shows job `id` (the route '#research/<id>'), after checking that /jobs lists it (an
     unknown id gets a message, not a poll of a 404); open('') keeps the job showing. On first
     mount with no id the newest unfinished job (queued, running or cancelling) is shown, and the
     address is left alone.
   Opening a job from the list, submitting one or a deep link rewrites the address to
   '#research/<id>' (history.replaceState, so no route change) while Research is on screen.

   Past jobs re-fetch every 5 s while any listed job is unfinished (and 5 s after a failed fetch)
   and re-render only when a row changed. 'Re-run with these settings' fills the form from the
   job's parameters without submitting; the document event 'research:rerun' (detail: { params })
   does the same.

   The current job is polled until its status is terminal (done, error, interrupted or
   cancelled). When a watched job that was seen unfinished (or was submitted from this page)
   finishes, it raises the document event 'app:refresh' (detail: 'knowledge') so the router
   re-fetches that screen; if Research is not on screen the page title is prefixed with
   '(run finished) ' (for every terminal status) until Research is shown again. A card that another job's card or a 'no such job' message
   replaces is destroyed first (its research-loop animation stops).

   The first-run text of Past jobs ('No research jobs yet.', shown when the ledger is empty too)
   carries the empty-ledger animation (results.js animOnce: it plays once per page session); the
   other empty and error texts carry none. */
import { el, int, isNum, toMs, errorBox, emptyBox, pendingText, screenHead, section, field, numberInput, table, dropAnims } from './dom.js';
import { ApiError, api } from './api.js';
import { wireForm, submitOnEnter, wholeNumber, requiredText } from './forms.js';
import { LIVE, TERMINAL, jobView, pollJob, jobBadge } from './jobs.js';
import { animOnce } from './results.js';

export const LIST_POLL_MS = 5000;
export const DOMAINS_RETRY_MS = 5000;
export const DOMAINS_FAILED = 'Domains could not be loaded; retrying…';
const DONE_PREFIX = '(run finished) ';

/* Field names of POST /research and the short names validation messages use for them. The form
   shows these as the field labels, except budget_seconds, whose label (SECONDS_LABEL) also says
   when the limit is checked. */
export const LABELS = { goal: 'Research goal', rounds: 'Rounds', q: 'False discovery rate (q)', domains: 'Domains',
  literature: 'Also propose hypotheses from the papers', budget_evaluations: 'Oracle evaluations', budget_seconds: 'Seconds' };
export const Q_HELP = 'Target share of false positives among promoted claims (0.1 = about 10%). Applies to every claim tested in this data directory.';
export const RESEARCH_BLURB = "Proposes hypotheses, tests them on each domain's oracle, and keeps only results that pass a "
  + 'false-discovery check and repeat on held-out seeds. A run can take minutes with a real oracle.';
export const GOAL_MAX = 4000;
/* The time budget is checked between oracle batches (ResearchProgram.run), so one batch can run past it. */
export const SECONDS_LABEL = 'Time budget (seconds; checked between oracle batches)';
/* What the goal does: program.run uses it for the safety screen and hands it to the literature
   proposer; the domain generators propose from their candidates and objectives without it. */
export const GOAL_HELP = 'The oracle tests candidates from the ticked domains on their fixed objectives. '
  + 'The goal is safety-screened and seeds literature proposals; it does not choose what is tested.';
/* k_per_round (research() in app.py, default 8; the API does not change it) caps each round's screening batch over all selected domains. */
export const ROUNDS_HELP = 'Each round tests up to 8 hypotheses across all ticked domains.';
export const RESEARCH_ENTER_HINT = 'Press Enter to start (Ctrl+Enter or Cmd+Enter also work). Press Shift+Enter for a new line.';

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
/* The Budget summary line: 'Budget: 2,000 evaluations, 600 s'. */
export function budgetSummary(evaluations, seconds) {
  const fmt = (v) => { const n = String(v ?? '').trim() === '' ? NaN : Number(v); return isNum(n) ? n.toLocaleString() : '—'; };
  return `Budget: ${fmt(evaluations)} evaluations, ${fmt(seconds)} s`;
}
/* A number in [min, max] from a form field, or an Error naming the field (q is not whole). */
function decimal(fd, name, label, min, max) {
  const raw = String(fd.get(name) ?? '').trim();
  const v = Number(raw);
  if (raw === '' || !isNum(v) || v < min || v > max) throw new Error(`${label}: enter a number from ${min} to ${max}.`);
  return v;
}
const fmtLimit = (s) => { const n = Number(s); return isNum(n) ? n.toLocaleString() : s; };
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
  const goal = el('textarea', { name: 'goal', required: true, rows: 2, 'aria-describedby': 'research-goal-help',
    placeholder: 'e.g. Find candidates with high predicted drug-likeness and low synthetic cost' });
  const rounds = numberInput('rounds', 3, { min: 1, max: 20, required: true, 'aria-describedby': 'research-rounds-help' });
  const q = numberInput('q', 0.1, { min: 0.001, max: 0.5, step: 'any', required: true, 'aria-describedby': 'research-q-help' });
  const evals = numberInput('budget_evaluations', 2000, { min: 1, max: 200000, required: true });
  const secs = numberInput('budget_seconds', 600, { min: 1, max: 7200, required: true });
  const lit = el('input', { type: 'checkbox', name: 'literature' });
  const domainsBox = el('div', { class: 'checks domain-checks' }, pendingText('Loading domains…'));
  const submit = el('button', { type: 'submit', class: 'primary', text: 'Start research' });
  const status = el('span');
  const submitError = el('div');               // a rejected submission; the job card below stays
  const current = el('div');
  const currentSection = section('Current run', current);
  currentSection.hidden = true;               // shown with the first job
  const past = el('div', {}, pendingText('Loading jobs…'));
  const budgetLine = el('summary', { text: budgetSummary(evals.value, secs.value) });
  const budget = el('details', {}, budgetLine, el('div', { class: 'row' }, field(LABELS.budget_evaluations, evals), field(SECONDS_LABEL, secs)));
  // Each help line sits directly under its own field.
  const helped = (label, input, id, text) => el('div', { class: 'field-help' }, field(label, input), el('p', { class: 'help', id, text }));
  const form = el('form', {},
    field(LABELS.goal, goal),
    el('p', { class: 'help', id: 'research-goal-help', text: `${GOAL_HELP} ${RESEARCH_ENTER_HINT}` }),
    el('div', { class: 'row row-top' }, helped(LABELS.rounds, rounds, 'research-rounds-help', ROUNDS_HELP),
      helped(LABELS.q, q, 'research-q-help', Q_HELP)),
    el('label', { class: 'field field-inline' }, lit, LABELS.literature),
    el('fieldset', { class: 'field' }, el('legend', { text: LABELS.domains }), domainsBox),
    budget,
    el('div', { class: 'form-actions' }, submit, status));
  submitOnEnter(goal, form);
  form.addEventListener('apierror', (e) => submitError.replaceChildren(errorBox(e.detail)));
  const syncBudget = () => { budgetLine.textContent = budgetSummary(evals.value, secs.value); };
  evals.addEventListener('input', syncBudget);
  secs.addEventListener('input', syncBudget);
  // 'invalid' does not bubble: a capturing listener sees it for every control. A field the browser
  // reports inside the closed Budget details is not focusable, so open it first.
  form.addEventListener('invalid', (e) => {
    const d = e.target && e.target.closest ? e.target.closest('details') : null;
    if (d && !d.open) d.open = true;
  }, true);

  // ---------- domains: ticks are kept by name across reloads ----------
  const ticks = new Map();
  let tickDefault = true;          // a domain with no tick of its own (all on, or a re-run's list)
  let domainsError = '';           // set while the last load failed; submitting is blocked
  let domainsKey = null;
  let domainsLoading = null;
  let domainsRetry = null;
  domainsBox.addEventListener('change', (e) => {
    if (e.target && e.target.name === 'domains') ticks.set(e.target.value, e.target.checked);
  });
  const ticked = (name) => (ticks.has(name) ? ticks.get(name) : tickDefault);
  const domainRow = (d, i) => {
    const name = String(d.name);
    const box = el('input', { type: 'checkbox', name: 'domains', value: name, checked: ticked(name) });
    const descId = `research-domain-${i}`;
    // The domain generator tests the first objective (app.py builds it with d.objectives[0]).
    const nObj = Array.isArray(d.objectives) ? d.objectives.length : 0;
    const facts = [nObj && `tested objective: ${d.objectives[0]}${nObj > 1 ? ` (first of ${nObj})` : ''}`,
      isNum(d.candidates) && `${int(d.candidates)} candidates`, d.oracle_label].filter(Boolean).join(' · ');
    if (d.description || facts) box.setAttribute('aria-describedby', descId);
    return el('div', {},
      el('label', {}, box, name, !d.oracle_label && d.oracle && el('span', { class: 'muted' }, ` (${d.oracle})`)),
      (d.description || facts) && el('p', { class: 'help', id: descId },
        d.description || '', d.description && facts ? el('br') : null, facts && el('span', { text: facts })));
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
      if (isNum(params[key])) { input.value = String(params[key]); if (input.setCustomValidity) input.setCustomValidity(''); }
    }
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
      w.update(job, meta);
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
  const showJob = (id, { focus = false, address = true, live = false } = {}) => {
    const view = jobView({ live });
    view.card.setAttribute('tabindex', '-1');
    currentSection.hidden = false;
    dropView();
    shownView = view;
    current.replaceChildren(view.card);
    shownId = id;
    watched = { id, update: view.update, sawLive: live, terminal: false };
    watch();
    if (address && onResearch()) history.replaceState(history.state, '', '#research/' + encodeURIComponent(id));
    if (focus) view.card.focus();
  };
  const notFound = (id) => {
    if (stopPolling) stopPolling();
    stopPolling = null;
    watched = null;
    shownId = id;
    currentSection.hidden = false;
    dropView();
    current.replaceChildren(emptyBox(`This server has no research job ${id}. Finished jobs are kept for a while and then dropped; results stay in Knowledge.`));
  };

  // ---------- past jobs ----------
  let listKey = null;
  let listTimer = null;
  let jobsLoading = null;
  let firstList = true;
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
        : emptyBox('No research jobs yet.', (host) => animOnce(host, 'empty-ledger')));
      return;
    }
    const action = (j, kind, text, onclick) => el('button', { type: 'button', class: 'link', 'data-job': j.id, 'data-action': kind, text, onclick });
    dropAnims(past);
    past.replaceChildren(table([
      { label: 'status', render: (j) => jobBadge(j) },
      { label: 'goal', render: (j) => (j.params && j.params.goal) || '—' },
      { label: 'settings', render: (j) => jobSettings(j.params) },
      { label: 'created', render: (j) => { const ms = toMs(j.created); return ms ? new Date(ms).toLocaleString() : '—'; } },
      { label: 'actions', cls: 'nowrap', render: (j) => el('span', { class: 'actions' },
        action(j, 'open', 'Open', () => showJob(j.id, { focus: true })), ' · ',
        el('button', { type: 'button', class: 'link', 'data-job': j.id, 'data-action': 're-run', text: 'Re-run',
          title: 'Fill the form with these settings', 'aria-label': 'Re-run with these settings', onclick: () => fill(j.params) })) },
    ], rows.map((j) => ({ data: j })), 'Past research jobs'));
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
    const body = { goal: requiredText(fd, 'goal', { empty: 'Enter a research goal.', max: GOAL_MAX, noun: 'goal' }, goal),
      rounds: wholeNumber(fd, 'rounds', LABELS.rounds, 1, 20),
      q: decimal(fd, 'q', LABELS.q, 0.001, 0.5),
      budget_evaluations: wholeNumber(fd, 'budget_evaluations', LABELS.budget_evaluations, 1, 200000),
      budget_seconds: wholeNumber(fd, 'budget_seconds', LABELS.budget_seconds, 1, 7200) };
    const picked = fd.getAll('domains');
    const all = domainsBox.querySelectorAll('input[name=domains]').length;
    if (all && picked.length === 0) throw new ApiError('Select at least one domain.', 400);
    if (all && picked.length < all) body.domains = picked;
    body.literature = lit.checked;            // explicit either way; the server's default is false
    let r;
    try {
      r = await api('/research', body, { signal });
    } catch (err) {
      const f = err && err.status === 422 ? fieldError(err.message) : null;
      if (!f) throw err;
      const input = form.querySelector(`[name="${f.name}"]`);
      const d = input && input.closest('details');
      if (d) d.open = true;                 // a closed details hides the field and its message
      if (input && typeof input.setCustomValidity === 'function') {
        input.setCustomValidity(f.text);   // cleared by the next edit of the field
        input.addEventListener('input', () => input.setCustomValidity(''), { once: true });
        input.reportValidity();
      }
      throw new ApiError(f.text, 422);
    }
    submittedId = r.job_id;
    showJob(r.job_id, { live: true });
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
      else showJob(id);
    });
  };

  main.append(screenHead('Research', RESEARCH_BLURB),
    form, submitError, currentSection, section('Past jobs', past));
  loadDomains();
  // First mount without '#research/<id>': show the newest unfinished job, if any.
  loadJobs().then((rows) => {
    if (!firstList) return;
    firstList = false;
    if (shownId || pendingOpen || !rows) return;
    const live = rows.find((j) => LIVE.has(j.status));
    if (live) showJob(live.id, { address: false });   // the address stays '#research'
  });
  return { focus: goal, refresh, open };
}
