/* A research job's status card (jobView) and the poller that keeps it current (pollJob).

   The card shows what GET /jobs/<id> says:
   - a header row: the status badge, the job id, the elapsed time, a note for the status, and a
     'Stop' button while the job is queued, running or cancelling (POST /jobs/<id>/cancel; a
     running job stops after its current oracle batch, a queued one is cancelled at once);
   - a line from the job's parameters: '<goal, 60 characters> · 3 rounds · q 0.1 · chemistry';
   - while queued: 'Queued for m:ss behind K run(s)' (K counted from GET /jobs, which pollJob
     reads while the job is queued);
   - while running or stopping: a progress line from job.progress ('Round 2 of 5 · testing on the
     oracle · 412 of 2,000 evaluations · 1:12 of 10:00') and a <progress max=1>;
   - once finished: the result (done, or cancelled with a result; results.js words how the run
     stopped from result.stopped_reason, never from the job status), an error box (error), or a
     warning with the message and 'Re-run with these settings' (interrupted by a server restart,
     or finished in an earlier server process whose result was not kept, `result_lost`).
   Three polite live regions, none of them rewritten on every poll: the status badge (changes
   with the status; once done, error, cancelled or interrupted it also holds a sentence for
   screen readers, e.g. 'done: 2 claims passed the statistical gate, pending human review'), the
   round line ('Round 2 of 5 finished: 16 claims tested so far', once per round that finishes
   while the card is open) and the Stop feedback. Focus is never moved, except that a focused
   Stop button that disappears hands focus to the card instead of dropping it on the page.
   'Re-run with these settings' raises the document event 'research:rerun' (detail: { params });
   research.js fills its form from it. This module does not import research.js.

   While the job is queued, running or stopping, the card body holds the research-loop animation
   (96 px, aria-hidden, outside the live regions; the round and phase stay in the text above it
   and no station of the loop stands for a phase): parked on frame 0 while queued, playing while
   running, stopped on the nearest rest frame while stopping ('cancelling'), and in the 'retrying'
   state (nearest rest frame, warn colour) while the poller cannot read the job. It is destroyed
   when the job reaches a finished status and by destroy(), which the screen calls before it
   replaces the card. */
import { el, int, isNum, toMs, elapsed, errorBox, emptyBox, badge, animHosts, dropAnims } from './dom.js';
import { api } from './api.js';
import { researchResult, GATE_PENDING } from './results.js';
import { mountAnim } from './anim.js';

/* Statuses of a job that is not finished yet; research.js imports this and TERMINAL. */
export const LIVE = new Set(['queued', 'running', 'cancelling']);
/* Statuses the server never moves a job out of; pollJob stops on any of them. */
export const TERMINAL = new Set(['done', 'error', 'interrupted', 'cancelled']);

/* Elapsed time as 'm:ss': live while running or stopping, start to finish once finished (null
   when the job never started or has no finish time), null while queued. */
export function jobElapsed(job) {
  const start = toMs(job.started);
  if (job.status === 'running' || job.status === 'cancelling') return start ? elapsed(Date.now() - start) : '—';
  if (job.status === 'done' || job.status === 'error') { const end = toMs(job.finished); return start && end ? elapsed(end - start) : '—'; }
  if (TERMINAL.has(job.status)) { const end = toMs(job.finished); return start && end ? elapsed(end - start) : null; }
  return null;
}

/* One line for the run's parameters: '<goal, cut at 60 characters> · N rounds · q 0.1 · domains'
   ('all domains' when the job names none); '' without parameters. */
export const GOAL_CHARS = 60;
export function jobHeader(p) {
  if (!p || typeof p !== 'object') return '';
  const goal = typeof p.goal === 'string' ? p.goal.trim().replace(/\s+/g, ' ') : '';
  const parts = [];
  if (goal) parts.push(goal.length > GOAL_CHARS ? goal.slice(0, GOAL_CHARS).trimEnd() + '…' : goal);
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
export function queuedNote(job, ahead, now = Date.now()) {
  const created = toMs(job.created);
  const wait = created ? `Queued for ${elapsed(Math.max(0, now - created))}` : 'Queued';
  if (!isNum(ahead)) return `${wait}…`;
  return ahead === 0 ? `${wait}; it starts next.` : `${wait} behind ${int(ahead)} run${ahead === 1 ? '' : 's'}.`;
}

/* The progress line of a running job, from job.progress (the program's latest report: {phase,
   round, rounds}, plus evaluations, budgets, tested and promoted after each round's save).
   `known` is the latest 'round done' report the card has seen, which supplies the evaluation
   count between rounds. Time is measured from job.started on this page's clock; the time budget
   is the job's (or the report's) budget_seconds. value = the largest of finished rounds / rounds,
   evaluations / budget and seconds / time budget, in [0, 1]. Returns {text, value, timed} or null
   when there is no usable report. */
const PHASES = { proposing: 'proposing hypotheses', testing: 'testing on the oracle',
  replicating: 'replicating on held-out seeds', 'round done': 'round finished' };
const positive = (...xs) => xs.find((x) => isNum(x) && x > 0) ?? null;
export function progressLine(job, known = null, now = Date.now()) {
  const p = job && job.progress;
  if (!p || typeof p !== 'object' || !isNum(p.round) || !isNum(p.rounds) || p.rounds <= 0) return null;
  const params = job.params && typeof job.params === 'object' ? job.params : {};
  const k = known && typeof known === 'object' ? known : {};
  const parts = [`Round ${int(p.round)} of ${int(p.rounds)}`];
  if (typeof p.phase === 'string' && p.phase) parts.push(Object.hasOwn(PHASES, p.phase) ? PHASES[p.phase] : p.phase);
  const evals = isNum(p.evaluations) ? p.evaluations : (isNum(k.evaluations) ? k.evaluations : null);
  const evalBudget = positive(p.budget_evaluations, k.budget_evaluations, params.budget_evaluations);
  if (evals != null && evalBudget != null) parts.push(`${int(evals)} of ${int(evalBudget)} evaluations`);
  const start = toMs(job.started);
  const secs = start ? Math.max(0, (now - start) / 1000) : (isNum(p.seconds) ? p.seconds : null);
  const secBudget = positive(p.budget_seconds, k.budget_seconds, params.budget_seconds);
  const timed = secs != null && secBudget != null;
  if (timed) parts.push(`${elapsed(secs * 1000)} of ${elapsed(secBudget * 1000)}`);
  const roundsDone = p.phase === 'round done' ? p.round : p.round - 1;
  const value = Math.min(1, Math.max(0, roundsDone / p.rounds,
    evals != null && evalBudget ? evals / evalBudget : 0, timed ? secs / secBudget : 0));
  return { text: parts.join(' · '), value, timed };
}
/* The round line for screen readers, from a 'round done' report; '' for any other report. */
export function roundFinished(p) {
  if (!p || p.phase !== 'round done' || !isNum(p.round) || !isNum(p.rounds)) return '';
  const tested = isNum(p.tested) ? `: ${int(p.tested)} claim${p.tested === 1 ? '' : 's'} tested so far` : '';
  return `Round ${int(p.round)} of ${int(p.rounds)} finished${tested}.`;
}

/* The sentence a screen reader hears when the job reaches a finished status ('' otherwise). It
   starts with the status word, which the badge shows. A cancelled job's sentence never says who
   stopped it: the run may have finished every round before the cancel arrived. */
/* The safety screen stopped the run before anything was tested: the job's badge reads 'blocked'
   (warn colour) instead of 'done'. /jobs rows carry `blocked`; a full job its result. */
export function isBlocked(job) {
  if (!job) return false;
  if (job.blocked === true) return true;
  const r = job.result && typeof job.result === 'object' ? job.result : null;
  return Boolean(r && r.stopped_reason === 'safety');
}
export const jobBadge = (job) => (isBlocked(job) ? el('span', { class: 'chip st-blocked' }, 'blocked') : badge(job.status));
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
const RUNNING_NOTE = 'Running: propose, critique, test, falsify…';

/* A warning (not an error) with the message and, when the job has parameters, 'Re-run with these
   settings', which raises 'research:rerun' with them. */
function rerunBox(job, text) {
  const params = job.params && typeof job.params === 'object' ? job.params : null;
  return el('div', { class: 'warning warn', role: 'note' }, el('span', { text }),
    params && ' ',
    params && el('button', { type: 'button', class: 'rerun', text: 'Re-run with these settings',
      onclick: () => document.dispatchEvent(new CustomEvent('research:rerun', { detail: { params } })) }));
}
/* fresh: the job finished while the card was open (researchResult then plays the promoted glyph
   when the run promoted a claim). */
function resultBody(job, fresh = false) {
  const r = job.result && typeof job.result === 'object' ? job.result : null;
  switch (job.status) {
    case 'error': return errorBox(job.error || 'The job failed without a message.');
    case 'interrupted': return rerunBox(job, job.error || INTERRUPTED);
    case 'done':
      if (job.result_lost) return rerunBox(job, RESULT_LOST.done);
      return r ? researchResult(r, { fresh }) : emptyBox('Job finished without a result payload.');
    case 'cancelled':
      if (job.result_lost) return rerunBox(job, RESULT_LOST.cancelled);
      if (r) return researchResult(r, { fresh });
      return emptyBox(job.started ? 'Stopped; the server sent no result. The claims tested before the stop are in the ledger (see Knowledge).'
        : 'Cancelled before it started; nothing was tested.');
    default: return '';
  }
}
/* The connection line for pollJob's meta: retrying, disconnected (the fetch itself failed) or
   given up after the retry window. Returns [text, card data-state]. */
function connection(meta) {
  if (!meta || !meta.retrying) return ['', null];
  if (meta.gaveUp) {
    return [`${meta.disconnected ? 'Could not reach the server' : 'Could not read the job status'} for 10 minutes; stopped checking. `
      + 'Open the job from Past jobs to check again.', 'stopped-checking'];
  }
  if (meta.disconnected) return [DISCONNECTED, 'disconnected'];
  return ['Could not read the job status; trying again…', 'retrying'];
}

/* One persistent card; update(job, meta) is called on every poll. meta (from pollJob) may carry
   {ahead} while queued and {retrying, disconnected, gaveUp} after failed polls. opts.live: the job
   counts as seen unfinished from the start (it was just submitted from this page), so a first
   update that already says 'done' still finished while the card was open. Returns
   { card, update, destroy }; destroy() stops the card's animations. */
export function jobView(opts = {}) {
  const status = el('span', { 'aria-live': 'polite', 'aria-atomic': 'true' });
  const id = el('span', { class: 'id' });
  const time = el('span', { class: 'muted' });
  const note = el('span', { class: 'pending' });
  const stop = el('button', { type: 'button', class: 'stop', hidden: true, text: 'Stop' });
  const header = el('div', { class: 'muted job-params', hidden: true });
  const line = el('span', { class: 'pending' });
  const bar = el('progress', { max: 1, value: 0, 'aria-label': 'Run progress' });
  const prog = el('div', { class: 'job-progress', hidden: true }, line, bar);
  const conn = el('div', { class: 'pending', hidden: true });
  const stopNote = el('div', { class: 'pending', 'aria-live': 'polite' });
  const rounds = el('div', { class: 'sr-only', 'aria-live': 'polite' });
  const body = el('div', { class: 'stack' });
  const card = el('div', { class: 'card stack' }, el('div', { class: 'job' }, status, id, time, note, stop),
    header, prog, conn, stopNote, rounds, body);
  let current = null;
  let lastMeta = {};
  let last = null;
  let known = null;              // the latest 'round done' report
  let roundKey;                  // the round last seen finished (undefined before the first update)
  let stopping = false;          // a cancel request is in flight
  let sawLive = Boolean(opts && opts.live);   // the card has seen the job unfinished

  // ---- the research-loop animation in the body while the job is unfinished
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
      const [host] = animHosts(1, 96);
      loop = { host, handle: mountAnim(host, 'research-loop', { loop: true }), state: null };
    }
    if (loop.host.parentNode !== body) body.replaceChildren(loop.host);
    const want = connState ? 'retrying' : status;
    if (loop.state !== want) { loop.state = want; loop.handle.setState(want); }
  };

  const update = (job, meta = {}) => {
    if (!job || typeof job !== 'object') return;
    current = job;
    lastMeta = meta || {};
    id.textContent = job.id || '';
    const head = jobHeader(job.params);
    header.textContent = head;
    header.hidden = !head;
    const goal = job.params && typeof job.params.goal === 'string' ? job.params.goal.trim() : '';
    if (goal.length > GOAL_CHARS) header.setAttribute('title', goal); else header.removeAttribute('title');

    const p = job.progress && typeof job.progress === 'object' ? job.progress : null;
    if (p && p.phase === 'round done') known = p;
    const pl = job.status === 'running' || job.status === 'cancelling' ? progressLine(job, known) : null;
    prog.hidden = !pl;
    if (pl) { line.textContent = pl.text; bar.setAttribute('value', String(pl.value)); }
    const e = jobElapsed(job);
    time.textContent = e == null || (pl && pl.timed) ? '' : `elapsed ${e}`;
    note.textContent = job.status === 'queued' ? queuedNote(job, lastMeta.ahead)
      : job.status === 'running' && !pl ? RUNNING_NOTE : '';
    const [connText, state] = connection(lastMeta);
    conn.textContent = connText;
    conn.hidden = !connText;
    if (state) card.setAttribute('data-state', state); else card.removeAttribute('data-state');
    const fresh = sawLive;
    if (LIVE.has(job.status)) sawLive = true;
    syncLoop(job.status, state);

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
    const live = LIVE.has(job.status);
    if (!live && !stop.hidden && document.activeElement === stop) card.focus({ preventScroll: true });
    stop.hidden = !live;
    if (job.status === 'cancelling') stopNote.textContent = STOPPING;
    else if (!live) stopNote.textContent = '';
    if (!live) {                       // a live body holds the loop, placed by syncLoop above
      dropAnims(body);
      body.replaceChildren(resultBody(job, fresh));
    }
  };

  stop.addEventListener('click', async () => {
    const j = current;
    if (stopping || !j || !j.id || !LIVE.has(j.status)) return;
    stopping = true;
    const queued = j.status === 'queued';
    stopNote.textContent = queued ? 'Taking the run off the queue…' : STOPPING;
    try {
      const r = await api(`/jobs/${encodeURIComponent(j.id)}/cancel`, {});
      const st = r && typeof r.status === 'string' ? r.status : null;
      // Show the new status now; the next poll confirms it.
      if (st && current && current.id === j.id && LIVE.has(current.status)) update({ ...current, status: st }, lastMeta);
    } catch (err) {
      stopNote.textContent = err && err.status === 409 ? 'The run had already finished.'
        : err && err.status === 404 ? 'This job is not known to the server.'
          : `Could not stop the run: ${err && err.message ? err.message : 'request failed'}`;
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
   {id, status: 'error', error}. Every other failure (network, 401, 429, 5xx) is transient: onUpdate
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
      onUpdate({ id, status: 'error', error: `This job is not known to the server (${err.message}). The server no longer knows job ${id}: `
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
