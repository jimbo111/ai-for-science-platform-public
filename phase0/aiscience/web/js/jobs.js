/* A research job's status card (jobView) and the poller that keeps it current (pollJob).

   The card shows what GET /jobs/<id> says:
   - a header row: the status badge, the job id, the time and, pushed to the right so it stays in
     one place in every state, the card's actions: 'Stop' while the job is queued, running or
     cancelling (POST /jobs/<id>/cancel; a running job stops after its current oracle batch, a
     queued one is cancelled at once; while the cancel is on its way or the job is stopping it
     reads 'Stopping…' with aria-disabled, stays focusable and does nothing); once done with a
     result, 'Review in ledger' (results.js ledgerHref) and 'Re-run'; once failed or cancelled,
     'Re-run with these settings'. The time is 'ran <duration>' once finished ('under 1 s',
     '12 s', else m:ss); while the job runs it is 'elapsed m:ss' only when the progress block shows
     no time figure (no time budget known), so the elapsed time is never shown twice;
   - the goal on its own line (two lines at most; the title holds the whole goal only when the
     clamp cuts it) over a line of settings: '3 rounds · q 0.1 · chemistry'. Both are left out
     once the body holds a result (the result shows the goal in full);
   - while queued, running or stopping, a two-column block: the research-loop animation (48 px,
     aria-hidden, outside the live regions; the round and phase stay in the text beside it and no
     station of the loop stands for a phase) and, beside it, a headline ('Queued 0:40 · starts
     next', 'Starting…', 'Round 2 of 5 · testing on the oracle'), the <progress max=1> bar, a row
     with what the bar measures ('1 of 5 rounds done · 412 of 2,000 evaluations', also the bar's
     aria-valuetext) and the time ('1:12 of 10:00 time budget'), '8 tested · 1 promoted so far'
     from the latest report that carries those counts, and a help line (queued: they run one at a
     time; running: what is saved when). Queued, the bar stands at 0; running before the first
     report, it is indeterminate. The queue count comes from GET /jobs, which pollJob reads while
     the job is queued;
   - once finished: the result (done, or cancelled with a result; results.js words how the run
     stopped from result.stopped_reason, never from the job status), the failure (error: 'The run
     failed: <message>' with the exception class name taken off, and the raw message in a closed
     'Technical details' disclosure), or a warning with the message and 'Re-run with these
     settings' (interrupted by a server restart, or finished in an earlier server process whose
     result was not kept, `result_lost`).
   While the poller cannot read the job, a warning notice says so ('Not updating' or 'Stopped
   checking' in bold, then what happens next); the figures are dimmed and the clock they use stays
   at the last successful read.
   Four polite live regions, none of them rewritten on every poll: the status badge (changes
   with the status; once done, error, cancelled or interrupted it also holds a sentence for
   screen readers, e.g. 'done: 2 claims passed the statistical gate, pending human review'), the
   round line ('Round 2 of 5 finished: 16 claims tested so far', once per round that finishes
   while the card is open), the connection notice (written when its state changes) and the Stop
   feedback. Focus is never moved, except that a focused Stop button that disappears hands focus
   to the card instead of dropping it on the page.
   Every 'Re-run' raises the document event 'research:rerun' (detail: { params }); research.js
   fills its form from it. This module does not import research.js.

   The animation is parked on frame 0 while queued, plays while running, stops on the nearest
   rest frame while stopping ('cancelling'), and takes the 'retrying' state (nearest rest frame,
   warn colour) while the poller cannot read the job. It is destroyed when the job reaches a
   finished status and by destroy(), which the screen calls before it replaces the card. */
import { el, int, isNum, toMs, elapsed, errorBox, emptyBox, badge, animHosts, dropAnims } from './dom.js';
import { api } from './api.js';
import { researchResult, ledgerHref, GATE_PENDING } from './results.js';
import { mountAnim } from './anim.js';

/* Statuses of a job that is not finished yet; research.js imports this and TERMINAL. */
export const LIVE = new Set(['queued', 'running', 'cancelling']);
/* Statuses the server never moves a job out of; pollJob stops on any of them. */
export const TERMINAL = new Set(['done', 'error', 'interrupted', 'cancelled']);

/* How long a finished run took: 'under 1 s', '12 s' under a minute, else m:ss. */
export function duration(ms) {
  if (!isNum(ms) || ms < 0) return '—';
  if (ms < 1000) return 'under 1 s';
  if (ms < 60000) return `${Math.floor(ms / 1000)} s`;
  return elapsed(ms);
}
/* The header's time: 'elapsed m:ss' while running or stopping, 'ran <duration>' once finished
   (null when the job never started or has no finish time), null while queued. `now` is the
   card's clock (held at the last successful read while the poller cannot reach the job). */
export function jobElapsed(job, now = Date.now()) {
  const start = toMs(job.started);
  if (job.status === 'running' || job.status === 'cancelling') return start ? `elapsed ${elapsed(now - start)}` : null;
  if (TERMINAL.has(job.status)) { const end = toMs(job.finished); return start && end ? `ran ${duration(end - start)}` : null; }
  return null;
}

/* The card's goal line: the goal with its white space collapsed ('' without one). */
export function jobGoal(p) {
  return p && typeof p === 'object' && typeof p.goal === 'string' ? p.goal.trim().replace(/\s+/g, ' ') : '';
}
/* The settings line under the goal: 'N rounds · q 0.1 · domains' ('all domains' when the job
   names none); '' without parameters. */
export function jobHeader(p) {
  if (!p || typeof p !== 'object') return '';
  const parts = [];
  if (isNum(p.rounds)) parts.push(`${p.rounds} round${p.rounds === 1 ? '' : 's'}`);
  if (isNum(p.q)) parts.push(`q ${p.q}`);
  parts.push(Array.isArray(p.domains) && p.domains.length ? p.domains.join(', ') : 'all domains');
  return parts.join(' · ');
}

/* The number of runs of the job's kind ahead of it: running or stopping ones, and queued ones
   submitted earlier. null when `jobs` is not a list. */
export function queueAhead(job, jobs) {
  if (!Array.isArray(jobs) || !job) return null;
  const kind = job.kind || 'research';
  const created = Number(job.created);
  return jobs.filter((j) => j && j.id !== job.id && (j.kind || 'research') === kind
    && (j.status === 'running' || j.status === 'cancelling'
      || (j.status === 'queued' && isNum(created) && Number(j.created) < created))).length;
}
/* The queued headline: 'Queued 0:40 · starts next', 'Queued 0:40 · 2 runs ahead', or just
   'Queued 0:40' while the queue has not been read. */
export function queuedNote(job, ahead, now = Date.now()) {
  const created = toMs(job.created);
  const wait = created ? `Queued ${elapsed(Math.max(0, now - created))}` : 'Queued';
  if (!isNum(ahead)) return wait;
  return ahead === 0 ? `${wait} · starts next` : `${wait} · ${int(ahead)} run${ahead === 1 ? '' : 's'} ahead`;
}

/* The progress of a running job, from job.progress (the program's latest report: {phase, round,
   rounds}, plus evaluations, budgets, tested and promoted after each round's save). `known` is
   the latest 'round done' report the card has seen, which supplies the counts between rounds.
   Time is measured from job.started on the card's clock (`now`); the time budget is the job's
   (or the report's) budget_seconds. Returns {head ('Round 2 of 5 · testing on the oracle'),
   done ('1 of 5 rounds done'), evals ('412 of 2,000 evaluations' or ''), figure (done and evals:
   what the bar measures), time ('1:12 of 10:00 time budget' or ''), soFar ('8 tested · 1
   promoted so far' or ''), text (head, figure and time on one line), value, timed} or null when
   there is no usable report. value = the largest of finished rounds / rounds, evaluations /
   budget and seconds / time budget, in [0, 1]. */
const PHASES = { proposing: 'proposing hypotheses', testing: 'testing on the oracle',
  replicating: 'replicating on held-out seeds', 'round done': 'round finished' };
const positive = (...xs) => xs.find((x) => isNum(x) && x > 0) ?? null;
export function progressLine(job, known = null, now = Date.now()) {
  const p = job && job.progress;
  if (!p || typeof p !== 'object' || !isNum(p.round) || !isNum(p.rounds) || p.rounds <= 0) return null;
  const params = job.params && typeof job.params === 'object' ? job.params : {};
  const k = known && typeof known === 'object' ? known : {};
  const headParts = [`Round ${int(p.round)} of ${int(p.rounds)}`];
  if (typeof p.phase === 'string' && p.phase) headParts.push(Object.hasOwn(PHASES, p.phase) ? PHASES[p.phase] : p.phase);
  const n = (key) => (isNum(p[key]) ? p[key] : (isNum(k[key]) ? k[key] : null));
  const evals = n('evaluations');
  const evalBudget = positive(p.budget_evaluations, k.budget_evaluations, params.budget_evaluations);
  const evalText = evals != null && evalBudget != null ? `${int(evals)} of ${int(evalBudget)} evaluations` : '';
  const { secs, secBudget, text: timeText } = timeFigure(job, k, now);
  const timed = Boolean(timeText);
  const tested = n('tested');
  const promoted = n('promoted');
  const soFar = tested != null ? `${int(tested)} tested${promoted != null ? ` · ${int(promoted)} promoted` : ''} so far` : '';
  const roundsDone = Math.max(0, p.phase === 'round done' ? p.round : p.round - 1);
  const done = `${int(roundsDone)} of ${int(p.rounds)} round${p.rounds === 1 ? '' : 's'} done`;
  const figure = [done, evalText].filter(Boolean).join(' · ');
  const value = Math.min(1, Math.max(0, roundsDone / p.rounds,
    evals != null && evalBudget ? evals / evalBudget : 0, timed ? secs / secBudget : 0));
  const head = headParts.join(' · ');
  return { head, done, evals: evalText, figure, time: timeText, soFar, text: [head, figure, timeText].filter(Boolean).join(' · '), value, timed };
}
/* The time figure of a started job: '0:43 of 10:00 time budget' ('' when the job has not
   started or no time budget is known), with the seconds behind it. */
export function timeFigure(job, known = null, now = Date.now()) {
  const p = job && job.progress && typeof job.progress === 'object' ? job.progress : {};
  const k = known && typeof known === 'object' ? known : {};
  const params = job && job.params && typeof job.params === 'object' ? job.params : {};
  const start = toMs(job && job.started);
  const secs = start ? Math.max(0, (now - start) / 1000) : (isNum(p.seconds) ? p.seconds : null);
  const secBudget = positive(p.budget_seconds, k.budget_seconds, params.budget_seconds);
  const text = secs != null && secBudget != null ? `${elapsed(secs * 1000)} of ${elapsed(secBudget * 1000)} time budget` : '';
  return { secs, secBudget, text };
}
/* The round line for screen readers, from a 'round done' report; '' for any other report. */
export function roundFinished(p) {
  if (!p || p.phase !== 'round done' || !isNum(p.round) || !isNum(p.rounds)) return '';
  const tested = isNum(p.tested) ? `: ${int(p.tested)} claim${p.tested === 1 ? '' : 's'} tested so far` : '';
  return `Round ${int(p.round)} of ${int(p.rounds)} finished${tested}.`;
}

/* The safety screen stopped the run before anything was tested: the job's badge reads 'blocked'
   (warn colour) instead of 'done'. /jobs rows carry `blocked`; a full job its result. */
export function isBlocked(job) {
  if (!job) return false;
  if (job.blocked === true) return true;
  const r = job.result && typeof job.result === 'object' ? job.result : null;
  return Boolean(r && r.stopped_reason === 'safety');
}
export const jobBadge = (job) => (isBlocked(job) ? el('span', { class: 'chip st-blocked' }, 'blocked') : badge(job.status));
/* The sentence a screen reader hears when the job reaches a finished status ('' otherwise). It
   starts with the status word, which the badge shows. A cancelled job's sentence never says who
   stopped it: the run may have finished every round before the cancel arrived. */
export function statusSentence(job) {
  const r = job.result && typeof job.result === 'object' ? job.result : null;
  if (isBlocked(job)) return 'blocked: the safety screen stopped this goal; nothing was tested';
  const outcome = (res) => {
    if (res.stopped_reason === 'safety' || (res.gate && res.gate !== GATE_PENDING)) return `stopped at the gate (${res.gate || 'safety screen'}); nothing was tested`;
    const n = Array.isArray(res.promoted) ? res.promoted.length : 0;
    return `${int(n)} claim${n === 1 ? '' : 's'} passed the statistical gate, pending human review`;
  };
  switch (job.status) {
    case 'done': return r ? `done: ${outcome(r)}` : 'done: the result was not kept; the tested claims are in the ledger';
    case 'error': return `error: ${String(job.error || 'the job failed without a message').slice(0, 120)}`;
    case 'cancelled':
      if (r) return `cancelled: ${outcome(r)}`;
      return job.result_lost || job.started ? 'cancelled: the result was not kept; the tested claims are in the ledger'
        : 'cancelled before it started: nothing was tested';
    case 'interrupted': return 'interrupted: the server stopped during this run; finished rounds are in the ledger';
    default: return '';
  }
}

export const STOPPING = 'Stopping after the current oracle batch. Results so far stay in the ledger.';
export const DISCONNECTED = 'Cannot reach the server. Still trying; this card updates when it is back.';
export const INTERRUPTED = 'The server stopped during this run. Rounds finished before the stop are saved in the ledger (see Knowledge); start the run again to continue.';
const RESULT_LOST = {
  done: 'This run finished before the server restarted, and its result was not kept. The claims it tested are in the ledger (see Knowledge).',
  cancelled: 'This run was stopped before the server restarted, and its result was not kept. The claims it tested are in the ledger (see Knowledge).',
};
/* The headline of a running job before its first progress report. */
export const STARTING = 'Starting…';
/* Under the queued headline: the jobs of one kind run one at a time (jobs.py, one worker per kind). */
export const QUEUED_HELP = 'Runs one at a time; this page keeps checking.';
/* Under the running figures: program.run saves the ledger after every round, and a stop saves what
   the stopped round recorded. */
export const SAVED_HELP = 'Results are saved to the ledger after each round. Stop keeps what has been tested.';
export const REVIEW_LINK = 'Review in ledger';

const paramsOf = (job) => (job && job.params && typeof job.params === 'object' ? job.params : null);
const rerun = (params) => () => document.dispatchEvent(new CustomEvent('research:rerun', { detail: { params } }));
/* A warning (not an error) with the message and, when the job has parameters, 'Re-run with these
   settings', which raises 'research:rerun' with them. */
function rerunBox(job, text) {
  const params = paramsOf(job);
  return el('div', { class: 'warning warn', role: 'note' }, el('span', { text }),
    params && ' ',
    params && el('button', { type: 'button', class: 'rerun', text: 'Re-run with these settings', onclick: rerun(params) }));
}
/* A failed run: 'The run failed: <message>' with a leading exception class name ('RuntimeError: ')
   taken off, and the message as the server sent it in a closed 'Technical details' disclosure.
   A client-side 'not known to the server' (job.gone, from pollJob) is said as it is. */
const EXC_PREFIX = /^([A-Z][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*):\s+([\s\S]+)$/;
export function failureText(message) {
  const raw = String(message || '').trim();
  if (!raw) return 'The run failed without a message.';
  const m = EXC_PREFIX.exec(raw);
  return m ? m[2].trim() : raw;
}
function failureBox(job) {
  if (job.gone) return errorBox(job.error || 'This job is not known to the server.');
  const raw = String(job.error || '').trim();
  if (!raw) return el('div', { class: 'error', role: 'alert' }, el('b', { text: 'The run failed' }), ' without a message.');
  return el('div', { class: 'error', role: 'alert' }, el('b', { text: 'The run failed:' }), ' ', failureText(raw),
    el('details', { class: 'tech' }, el('summary', { text: 'Technical details' }), el('pre', { class: 'raw', text: raw })));
}
/* A result the body shows in full (its goal and summary), not a stop at a gate. */
const fullResult = (job) => {
  const r = job.result && typeof job.result === 'object' ? job.result : null;
  if (!r || job.result_lost || !(job.status === 'done' || job.status === 'cancelled')) return false;
  return !(r.stopped_reason === 'safety' || (r.gate && r.gate !== GATE_PENDING));
};
/* fresh: the job finished while the card was open (researchResult then plays the promoted glyph
   when the run promoted a claim). */
function resultBody(job, fresh = false) {
  const r = job.result && typeof job.result === 'object' ? job.result : null;
  const params = paramsOf(job);
  switch (job.status) {
    case 'error': return failureBox(job);
    case 'interrupted': return rerunBox(job, job.error || INTERRUPTED);
    case 'done':
      if (job.result_lost) return rerunBox(job, RESULT_LOST.done);
      return r ? researchResult(r, { fresh, params }) : emptyBox('Job finished without a result payload.');
    case 'cancelled':
      if (job.result_lost) return rerunBox(job, RESULT_LOST.cancelled);
      if (r) return researchResult(r, { fresh, params });
      return emptyBox(job.started ? 'Stopped; the server sent no result. The claims tested before the stop are in the ledger (see Knowledge).'
        : 'Cancelled before it started; nothing was tested.');
    default: return '';
  }
}
/* The header actions of a finished job (Stop is added after them while the job is live). */
function finishedActions(job) {
  const params = paramsOf(job);
  if (job.status === 'done' && fullResult(job)) {
    return [el('a', { class: 'ledger-link', href: ledgerHref(job.result), text: REVIEW_LINK }),
      params && el('button', { type: 'button', class: 'rerun', text: 'Re-run', title: 'Fill the form with these settings',
        'aria-label': 'Re-run with these settings', onclick: rerun(params) })];
  }
  if ((job.status === 'error' || job.status === 'cancelled') && params && !job.result_lost) {
    return [el('button', { type: 'button', class: 'rerun', text: 'Re-run with these settings', onclick: rerun(params) })];
  }
  return [];
}
/* The connection notice for pollJob's meta: retrying, disconnected (the fetch itself failed) or
   given up after the retry window. Returns [bold lead, sentence, card data-state]. */
export function connection(meta) {
  if (!meta || !meta.retrying) return ['', '', null];
  if (meta.gaveUp) {
    return ['Stopped checking', `${meta.disconnected ? 'Could not reach the server' : 'Could not read the job status'} for 10 minutes; stopped checking. `
      + 'Open the job from Past jobs to check again.', 'stopped-checking'];
  }
  if (meta.disconnected) return ['Not updating', DISCONNECTED, 'disconnected'];
  return ['Not updating', 'Could not read the job status; trying again…', 'retrying'];
}

/* One persistent card; update(job, meta) is called on every poll. meta (from pollJob) may carry
   {ahead} while queued and {retrying, disconnected, gaveUp} after failed polls. opts.live: the job
   counts as seen unfinished from the start (it was just submitted from this page), so a first
   update that already says 'done' still finished while the card was open. Returns
   { card, update, destroy }; destroy() stops the card's animations. */
export function jobView(opts = {}) {
  const status = el('span', { 'aria-live': 'polite', 'aria-atomic': 'true' });
  const id = el('span', { class: 'id' });
  const time = el('span', { class: 'job-time' });
  const stop = el('button', { type: 'button', class: 'stop', hidden: true, text: 'Stop' });
  const actions = el('span', { class: 'job-actions' }, stop);
  const goalLine = el('p', { class: 'job-card-goal clamp-2', hidden: true });
  const header = el('p', { class: 'job-params', hidden: true });
  const headline = el('p', { class: 'job-headline' });
  const bar = el('progress', { max: 1, value: 0, 'aria-label': 'Run progress' });
  const evalsText = el('span', { class: 'job-figure' });
  const timeText = el('span', { class: 'job-clock' });
  const prog = el('div', { class: 'job-progress' }, bar, el('div', { class: 'job-figures' }, evalsText, timeText));
  const soFar = el('p', { class: 'job-sofar', hidden: true });
  const liveHelp = el('p', { class: 'help job-live-help', hidden: true });
  const animSlot = el('div', { class: 'job-anim' });
  const liveBox = el('div', { class: 'job-live', hidden: true }, animSlot, el('div', { class: 'job-live-text' }, headline, prog, soFar, liveHelp));
  const conn = el('div', { class: 'job-conn', 'aria-live': 'polite' });
  const stopNote = el('div', { class: 'pending', 'aria-live': 'polite' });
  const rounds = el('div', { class: 'sr-only', 'aria-live': 'polite' });
  const body = el('div', { class: 'stack' });
  const card = el('div', { class: 'card stack job-card' }, el('div', { class: 'job' }, status, id, time, actions),
    goalLine, header, liveBox, conn, stopNote, rounds, body);
  let current = null;
  let lastMeta = {};
  let last = null;
  let known = null;              // the latest 'round done' report
  let roundKey;                  // the round last seen finished (undefined before the first update)
  let stopping = false;          // a cancel request is in flight
  let connKey = null;            // the connection state the notice shows
  let clock = Date.now();        // the time of the last successful read: the figures' clock
  let sawLive = Boolean(opts && opts.live);   // the card has seen the job unfinished

  // ---- the research-loop animation beside the progress text while the job is unfinished
  let loop = null;               // { host, handle, state }
  const dropLoop = () => {
    if (!loop) return;
    loop.handle.destroy();
    loop.host.remove();
    loop = null;
  };
  /* mountAnim's state for the loop: 'queued' parks on frame 0, 'running' plays, 'cancelling' and
     'retrying' stop on the nearest rest frame ('retrying' also turns the traveller to --warn). */
  const syncLoop = (status, connState) => {
    if (!LIVE.has(status)) { dropLoop(); return; }
    if (!loop) {
      const [host] = animHosts(1, 48);
      loop = { host, handle: mountAnim(host, 'research-loop', { loop: true }), state: null };
    }
    if (loop.host.parentNode !== animSlot) animSlot.replaceChildren(loop.host);
    const want = connState ? 'retrying' : status;
    if (loop.state !== want) { loop.state = want; loop.handle.setState(want); }
  };
  /* Stop reads 'Stopping…' and is aria-disabled (still focusable; a click does nothing) while a
     cancel is on its way or the job is stopping; 'Stop' again on any other live status. */
  const syncStop = (busy) => {
    stop.textContent = busy ? 'Stopping…' : 'Stop';
    if (busy) stop.setAttribute('aria-disabled', 'true'); else stop.removeAttribute('aria-disabled');
  };
  /* The title holds the whole goal only while the two-line clamp cuts it (no layout: no title). */
  const syncGoalTitle = () => {
    const cut = !goalLine.hidden && goalLine.scrollHeight > goalLine.clientHeight + 1;
    if (cut) goalLine.setAttribute('title', goalLine.textContent); else goalLine.removeAttribute('title');
  };
  if (typeof ResizeObserver === 'function') new ResizeObserver(syncGoalTitle).observe(goalLine);
  const setBar = (value, text) => {
    if (value == null) bar.removeAttribute('value'); else bar.setAttribute('value', String(value));
    bar.setAttribute('aria-valuetext', text);
  };

  const update = (job, meta = {}) => {
    if (!job || typeof job !== 'object') return;
    current = job;
    lastMeta = meta || {};
    const [connLead, connText, state] = connection(lastMeta);
    if (!state) clock = Date.now();
    const now = clock;
    id.textContent = job.id || '';
    const full = fullResult(job);
    const goal = full ? '' : jobGoal(job.params);
    if (goalLine.textContent !== goal) goalLine.textContent = goal;
    goalLine.hidden = !goal;
    const head = full ? '' : jobHeader(job.params);
    header.textContent = head;
    header.hidden = !head;
    syncGoalTitle();

    const p = job.progress && typeof job.progress === 'object' ? job.progress : null;
    if (p && p.phase === 'round done') known = p;
    const live = LIVE.has(job.status);
    const started = job.status === 'running' || job.status === 'cancelling';
    const pl = started ? progressLine(job, known, now) : null;
    liveBox.hidden = !live;
    let help = '';
    if (job.status === 'queued') {
      headline.textContent = queuedNote(job, lastMeta.ahead, now);
      setBar(0, 'Queued');
      evalsText.textContent = '';
      timeText.textContent = '';
      help = QUEUED_HELP;
    } else if (pl) {
      headline.textContent = pl.head;
      setBar(pl.value, pl.figure);
      // Each part keeps to one line; a narrow card wraps at the separator.
      evalsText.replaceChildren(...[pl.done, pl.evals].filter(Boolean)
        .flatMap((t, i) => [i ? ' · ' : null, el('span', { class: 'nowrap', text: t })]).filter(Boolean));
      timeText.textContent = pl.time;
      if (job.status === 'running') help = SAVED_HELP;
    } else if (started) {
      // No progress report yet: the same block with an indeterminate bar, so nothing jumps later.
      headline.textContent = job.status === 'running' ? STARTING : 'Stopping…';
      setBar(null, 'Starting');
      evalsText.textContent = '';
      timeText.textContent = timeFigure(job, known, now).text;
      if (job.status === 'running') help = SAVED_HELP;
    } else {
      headline.textContent = '';
    }
    soFar.textContent = pl ? pl.soFar : '';
    soFar.hidden = !soFar.textContent;
    liveHelp.textContent = help;
    liveHelp.hidden = !help;
    const e = jobElapsed(job, now);
    time.textContent = e == null || (started && timeText.textContent) ? '' : e;
    // The notice is rewritten only when the connection state changes (it is a live region).
    if ((state || null) !== connKey) {
      connKey = state || null;
      conn.replaceChildren(...(state ? [el('div', { class: 'warning warn' }, el('b', { text: connLead }), el('span', { text: connText }))] : []));
    }
    if (state) card.setAttribute('data-state', state); else card.removeAttribute('data-state');
    const fresh = sawLive;
    if (live) sawLive = true;
    syncLoop(job.status, state);
    if (live) syncStop(stopping || job.status === 'cancelling');

    // The round line: only when a round finishes while the card is open, once per round.
    const key = p && p.phase === 'round done' && isNum(p.round) ? p.round : null;
    if (roundKey === undefined) roundKey = key;
    else if (key != null && key !== roundKey) { roundKey = key; rounds.textContent = roundFinished(p); }

    if (job.status === last) return;
    last = job.status;
    const sentence = statusSentence(job);
    const word = isBlocked(job) ? 'blocked' : String(job.status || 'unknown');
    status.replaceChildren(jobBadge(job),
      sentence ? el('span', { class: 'sr-only', text: sentence.startsWith(word) ? sentence.slice(word.length) : ` ${sentence}` }) : '');
    if (!live && !stop.hidden && document.activeElement === stop) card.focus({ preventScroll: true });
    stop.hidden = !live;
    actions.replaceChildren(...(live ? [] : finishedActions(job)).filter(Boolean), stop);
    if (job.status === 'cancelling') stopNote.textContent = STOPPING;
    else if (!live) stopNote.textContent = '';
    if (!live) {
      dropAnims(body);
      body.replaceChildren(resultBody(job, fresh));
    }
  };

  stop.addEventListener('click', async () => {
    const j = current;
    if (stopping || !j || !j.id || !LIVE.has(j.status) || j.status === 'cancelling') return;
    stopping = true;
    syncStop(true);
    const queued = j.status === 'queued';
    stopNote.textContent = queued ? 'Taking the run off the queue…' : STOPPING;
    try {
      const r = await api(`/jobs/${encodeURIComponent(j.id)}/cancel`, {});
      const st = r && typeof r.status === 'string' ? r.status : null;
      stopping = false;
      // Show the new status now; the next poll confirms it.
      if (st && current && current.id === j.id && LIVE.has(current.status)) update({ ...current, status: st }, lastMeta);
    } catch (err) {
      stopping = false;
      stopNote.textContent = err && err.status === 409 ? 'The run had already finished.'
        : err && err.status === 404 ? 'This job is not known to the server.'
          : `Could not stop the run: ${err && err.message ? err.message : 'request failed'}`;
      if (current && LIVE.has(current.status)) syncStop(current.status === 'cancelling');
    } finally {
      stopping = false;
    }
  });
  const destroy = () => { dropLoop(); dropAnims(body); };
  return { card, update, destroy };
}

/* pollJob(id, onUpdate) reads GET /jobs/<id> every POLL_MS until the job reaches a TERMINAL
   status, calling onUpdate(job, meta) after each read; returns stop(). While the job is queued
   it also reads GET /jobs (at most every QUEUE_EVERY_MS) and passes meta {ahead}.
   Only a 404 ends polling early: the server does not know the job, and onUpdate gets a client-side
   {id, status: 'error', gone: true, error}. Every other failure (network, 401, 429, 5xx) is transient: onUpdate
   gets the last job read with meta {retrying: n} ({retrying: n, disconnected: true} when the
   request never reached the server), and the next read waits RETRY_DELAYS_MS (1.5 s, 3 s, 5 s,
   then 10 s). After RETRY_WINDOW_MS (10 minutes) of failures in a row it stops, with meta
   {..., gaveUp: true}; opening the job again starts a new poll. */
export const POLL_MS = 1500;
export const RETRY_DELAYS_MS = [1500, 3000, 5000, 10000];
export const RETRY_WINDOW_MS = 10 * 60 * 1000;
export const QUEUE_EVERY_MS = 5000;
export const retryDelay = (failures) => RETRY_DELAYS_MS[Math.max(0, Math.min(failures, RETRY_DELAYS_MS.length) - 1)];
export const isGone = (err) => Boolean(err) && err.status === 404;

export function pollJob(id, onUpdate) {
  let stopped = false, timer = null, failures = 0, since = 0, lastJob = { id, status: 'queued' };
  let ahead = null, queueAt = null;
  const readQueue = async () => {
    if (lastJob.status !== 'queued') { ahead = null; return; }
    if (queueAt != null && Date.now() - queueAt < QUEUE_EVERY_MS) return;
    queueAt = Date.now();
    try { ahead = queueAhead(lastJob, await api('/jobs')); } catch (_) { /* keep the last count */ }
  };
  const tick = async () => {
    if (stopped) return;
    let job = null, err = null;
    try { job = await api('/jobs/' + encodeURIComponent(id)); } catch (e) { err = e || new Error('request failed'); }
    if (stopped) return;
    let delay = POLL_MS;
    if (!err) {
      failures = 0;
      if (job && typeof job === 'object') lastJob = job;
      await readQueue();
      if (stopped) return;
      if (lastJob.status === 'queued' && ahead != null) onUpdate(lastJob, { ahead }); else onUpdate(lastJob);
      if (TERMINAL.has(lastJob.status)) return;
    } else if (isGone(err)) {
      onUpdate({ id, status: 'error', gone: true, error: `This job is not known to the server (${err.message}). The server no longer knows job ${id}: `
        + 'finished jobs are dropped after a while, and their results stay in Knowledge.' });
      return;
    } else {
      if (failures === 0) since = Date.now();
      failures += 1;
      const meta = { retrying: failures };
      if (err.status === 0) meta.disconnected = true;
      if (Date.now() - since >= RETRY_WINDOW_MS) { onUpdate(lastJob, { ...meta, gaveUp: true }); return; }
      onUpdate(lastJob, meta);
      delay = retryDelay(failures);
    }
    timer = setTimeout(tick, delay);
  };
  tick();
  return () => { stopped = true; clearTimeout(timer); };
}
