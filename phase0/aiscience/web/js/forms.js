/* Form plumbing shared by the screens: one request at a time with visible progress, a way to stop
   waiting, and Enter-to-submit.

   wireForm(form, submitButton, statusSlot, handler, opts) runs handler(formData, { signal }) on
   submit, with the submit button disabled until it settles.
   - statusSlot becomes a polite live region (role=status, aria-live=polite) and wireForm sets only
     its text: 'Working…'; after 15 s the line about slow self-hosted models is added; then the done
     text: the string the handler returns, else opts.doneText, else 'Done in N s'. A string passed
     as opts is the doneText.
   - While the server is still building its corpus index (health.js reports it through
     setServerState), the progress text is waitingText(<stage>) instead of 'Working…' and follows
     the stage; the request is still sent and runs once the index is ready. When the server becomes
     ready during the request the text turns into the ordinary progress text ('Working…', with the
     slow-model line after 15 s). Progress text another message has replaced (e.g. the busy
     message) is left alone.
   - Beside the slot, outside the live region: the scan-rows animation (20 px, aria-hidden, just
     before the slot), mounted only once the request has run SCAN_DELAY_MS (a fast answer never
     shows it) and destroyed when the request settles; the elapsed time (m:ss, updated every
     second) and a 'Stop waiting' button. Stop waiting aborts `signal` (pass it on as
     api(path, body, { signal })) and says the server may still finish; the form is released at
     once even when the handler ignores the signal. opts.timeoutMs aborts the same way and reports
     TIMEOUT_MESSAGE as an error.
   - opts.result: the node holding the previous result. While a request runs it stays on screen
     with class 'stale' and aria-busy=true, under the line STALE_NOTE.
   - A submit while busy sends nothing and says so in the status slot (BUSY_MESSAGE); after
     BUSY_SHOWN_MS the progress text comes back if the request is still running.
   - Focus: the submit button is disabled while busy, and a browser then drops focus to <body>;
     when the request settles and focus is on <body> (or nowhere, or still on the button), it
     goes back to the submit button. The same happens after 'Stop waiting', whose button is
     hidden while it has focus.
   - Leaving the page while any wired form is busy asks for confirmation (beforeunload): one
     listener for the page, added when the first form becomes busy and removed when the last one
     settles (success, error, stop or timeout).
   - A failure clears the status text and raises the form's 'apierror' event (detail: the error
     message); stopping raises nothing.
   Helpers for the screens: resultHeading (an h2 naming the request answered), showFormError (an
   error box above a kept result), wholeNumber (a required numeric field, never a silent default),
   requiredText (a text field that must hold something besides spaces, within a length limit),
   setFieldError / clearFieldErrors (an inline message under a field), lengthCounter,
   revealResult and submitOnEnter. */
import { el, elapsed, animHosts, prefersReducedMotion } from './dom.js';
import { mountAnim } from './anim.js';

export const SLOW_AFTER_MS = 15000;
export const WORKING = 'Working…';
export const SLOW_NOTE = 'Answers from self-hosted models can take a minute or more.';
export const BUSY_MESSAGE = 'The previous request is still running. Choose "Stop waiting" to send a new one.';
export const BUSY_SHOWN_MS = 4000;
export const ENTER_HINT = 'Press Enter to send. Press Shift+Enter for a new line.';
export const STOPPED_MESSAGE = 'Stopped waiting. The server may still finish this request.';
export const STALE_NOTE = 'Showing the previous result while the new one is prepared.';
export const TIMEOUT_MESSAGE = 'No answer after 5 minutes. The server may be overloaded or a model endpoint may be down.';
export const SCAN_DELAY_MS = 300;

/* Whether the server's corpus index is ready, as health.js last saw it (assumed ready until a
   /health answer says otherwise). */
let serverReady = true;
let serverStage = '';
export function setServerState(ready, stage = '') {
  serverReady = Boolean(ready);
  serverStage = serverReady ? '' : String(stage || 'starting');
}
export const serverState = () => ({ ready: serverReady, stage: serverStage });
export const waitingText = (stage) => `Waiting for the corpus index (${stage || 'starting'})… your request will run when it is ready`;
/* The progress line for a request that has run for `ms`. */
function progressText(ms) {
  if (!serverReady) return waitingText(serverStage);
  return ms >= SLOW_AFTER_MS ? `${WORKING} ${SLOW_NOTE}` : WORKING;
}

const guardUnload = (e) => { e.preventDefault(); e.returnValue = ''; };
let busyForms = 0;            // wired forms with a request running; the guard is on while > 0
function holdUnload() {
  if (busyForms++ === 0) window.addEventListener('beforeunload', guardUnload);
}
function releaseUnload() {
  if (busyForms > 0 && --busyForms === 0) window.removeEventListener('beforeunload', guardUnload);
}

export function wireForm(form, submitButton, statusSlot, handler, opts = {}) {
  const o = typeof opts === 'string' ? { doneText: opts } : (opts || {});
  statusSlot.setAttribute('role', 'status');
  statusSlot.setAttribute('aria-live', 'polite');
  const clock = el('span', { class: 'muted elapsed' });
  const stop = el('button', { type: 'button', class: 'link stop-waiting', text: 'Stop waiting' });
  const extras = el('span', { class: 'muted', hidden: true }, clock, ' ', stop);
  let busy = null;            // the running request: { controller, why }
  let busyTimer = null;       // brings the progress text back after BUSY_MESSAGE
  const bodyHasFocus = () => !document.activeElement || document.activeElement === document.body;

  stop.addEventListener('click', () => {
    if (!busy || busy.why) return;
    busy.why = 'stop';
    busy.controller.abort();
  });
  let progress = null;        // the running request's progress text, for after BUSY_MESSAGE

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (busy) {
      statusSlot.textContent = BUSY_MESSAGE;
      clearTimeout(busyTimer);
      const run = busy;
      busyTimer = setTimeout(() => {
        if (busy === run && statusSlot.textContent === BUSY_MESSAGE && progress) statusSlot.textContent = progress.restore();
      }, BUSY_SHOWN_MS);
      return;
    }
    const run = { controller: new AbortController(), why: '' };
    busy = run;
    form.dataset.busy = '1';
    submitButton.disabled = true;
    const started = Date.now();
    let shown = progressText(0);   // the progress text this request last set
    statusSlot.textContent = shown;
    progress = { restore: () => (shown = progressText(Date.now() - started)) };
    if (!extras.isConnected && statusSlot.parentNode) statusSlot.after(extras);
    clock.textContent = elapsed(0);
    extras.hidden = false;
    const tick = setInterval(() => {
      const ms = Date.now() - started;
      clock.textContent = elapsed(ms);
      const next = progressText(ms);
      if (next !== shown && statusSlot.textContent === shown) statusSlot.textContent = shown = next;
    }, 1000);
    // The activity mark: only for a request still running after SCAN_DELAY_MS.
    let scan = null;
    const scanTimer = setTimeout(() => {
      if (!statusSlot.parentNode) return;
      const [host] = animHosts(1, 20);
      statusSlot.before(host);
      scan = { host, handle: mountAnim(host, 'scan-rows', { loop: true }) };
    }, SCAN_DELAY_MS);
    const timer = o.timeoutMs > 0 ? setTimeout(() => {
      if (run.why) return;
      run.why = 'timeout';
      run.controller.abort();
    }, o.timeoutMs) : null;
    const kept = o.result && o.result.childNodes.length ? o.result : null;
    const note = kept ? el('p', { class: 'muted stale-note', text: STALE_NOTE }) : null;
    if (kept) {
      kept.classList.add('stale');
      kept.setAttribute('aria-busy', 'true');
      kept.before(note);
    }
    // Settles when the handler does or as soon as the request is aborted, whichever comes first.
    const work = Promise.resolve().then(() => handler(new FormData(form), { signal: run.controller.signal }));
    work.catch(() => {});      // a handler still running after a stop must not be an unhandled rejection
    const aborted = new Promise((_, reject) => run.controller.signal.addEventListener('abort', () => reject(new Error('aborted'))));
    aborted.catch(() => {});
    holdUnload();              // released in the finally below, on every exit path
    try {
      const summary = await Promise.race([work, aborted]);
      statusSlot.textContent = typeof summary === 'string' && summary ? summary
        : (o.doneText || `Done in ${((Date.now() - started) / 1000).toFixed(1)} s`);
    } catch (err) {
      if (run.why === 'stop') {
        statusSlot.textContent = STOPPED_MESSAGE;
      } else {
        statusSlot.textContent = '';
        form.dispatchEvent(new CustomEvent('apierror', { detail: run.why === 'timeout' ? TIMEOUT_MESSAGE : err.message }));
      }
    } finally {
      clearInterval(tick);
      clearTimeout(timer);
      clearTimeout(scanTimer);
      if (scan) { scan.handle.destroy(); scan.host.remove(); }
      extras.hidden = true;
      if (kept) {
        kept.classList.remove('stale');
        kept.removeAttribute('aria-busy');
        note.remove();
      }
      releaseUnload();
      clearTimeout(busyTimer);
      busy = null;
      progress = null;
      delete form.dataset.busy;
      submitButton.disabled = false;
      // Focus on <body>, on the hidden Stop waiting button or still on the (just disabled) submit
      // button goes back to the submit button; focus the handler moved elsewhere stays there.
      const a = document.activeElement;
      if ((bodyHasFocus() || extras.contains(a) || a === submitButton) && submitButton.isConnected) submitButton.focus({ preventScroll: true });
    }
  });
}
/* A result heading that names the request it answers: the label, then the request on its own
   muted, quoted line (both inside the h2, so heading navigation reads them together). A request
   longer than ECHO_MAX characters is cut, at a word boundary when one is near, with an ellipsis.
   The heading takes focus programmatically (tabindex -1). */
export const ECHO_MAX = 300;
export function clipText(text, max) {
  const s = String(text == null ? '' : text).trim();
  if (s.length <= max) return s;
  const cut = s.slice(0, max - 1);
  const space = cut.lastIndexOf(' ');
  return (space >= max * 0.6 ? cut.slice(0, space) : cut).trimEnd() + '…';
}
export function resultHeading(label, request) {
  return el('h2', { class: 'result-head', tabindex: -1 }, label, el('br'), el('span', { class: 'muted', text: `“${clipText(request, ECHO_MAX)}”` }));
}
/* Scrolls a new result's heading to the top of the view when it starts in the lower part of the
   visible page (below REVEAL_BELOW of the viewport height) or below it: on a phone the result can
   start low on the screen or below the fold, and the page may have been scrolled to the footer
   while the request ran. Focus is left where it is. The check and the scroll wait for the next
   frame: the handler calls this before wireForm writes the summary and hides the progress row
   (taller on a coarse pointer, with its 44 px Stop waiting target), and a smooth scroll started
   before that row shrinks would overshoot and leave the heading under the sticky nav strip. */
export const REVEAL_BELOW = 0.6;
export function revealResult(node) {
  if (!node || typeof node.getBoundingClientRect !== 'function') return;
  const reveal = () => {
    if (!node.isConnected) return;
    if (node.getBoundingClientRect().top > window.innerHeight * REVEAL_BELOW) {
      node.scrollIntoView({ block: 'start', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
    }
  };
  if (typeof requestAnimationFrame === 'function') requestAnimationFrame(reveal); else reveal();
}
/* An error box above a kept result says which request the result below belongs to. The box reads
   as errorBox does ('Error: <message>'), with 'Error:' as its bold lead. */
export function showFormError(slot, result, message) {
  const box = el('div', { class: 'error', role: 'alert' }, el('b', { text: 'Error:' }), ' ', message);
  if (result.childNodes.length) slot.replaceChildren(box, el('p', { class: 'muted', text: 'The result below is from your previous request.' }));
  else slot.replaceChildren(box);
}
/* Inline field errors. setFieldError(input, message) marks the field (aria-invalid="true"), puts
   the message in a <p class="field-error" id="<input id or name>-error"> right after the field's
   wrapper (the .field or label holding it, else the input itself) and adds that id to the
   input's aria-describedby; the next 'input' or 'change' event on the field removes all three.
   A second call for the same field replaces the message. clearFieldErrors(form) removes every
   such message in the form at once. Returns the message node. */
let fieldErrorSeq = 0;
function dropFieldError(input) {
  const id = input.dataset ? input.dataset.errorId : '';
  if (!id) return;
  const msg = document.getElementById(id);
  if (msg) msg.remove();
  input.removeAttribute('aria-invalid');
  const rest = String(input.getAttribute('aria-describedby') || '').split(/\s+/).filter((t) => t && t !== id);
  if (rest.length) input.setAttribute('aria-describedby', rest.join(' ')); else input.removeAttribute('aria-describedby');
  delete input.dataset.errorId;
}
export function setFieldError(input, message) {
  if (!input) return null;
  dropFieldError(input);
  const base = input.id || input.getAttribute('name') || `field-${++fieldErrorSeq}`;
  const id = `${base}-error`;
  const msg = el('p', { class: 'field-error', id, text: message });
  const wrap = (input.closest && (input.closest('.field') || input.closest('label'))) || input;
  wrap.after(msg);
  input.setAttribute('aria-invalid', 'true');
  const ids = String(input.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean);
  input.setAttribute('aria-describedby', [...ids, id].join(' '));
  input.dataset.errorId = id;
  const clear = () => {
    input.removeEventListener('input', clear);
    input.removeEventListener('change', clear);
    if (input.dataset.errorId === id) dropFieldError(input);
  };
  input.addEventListener('input', clear);
  input.addEventListener('change', clear);
  return msg;
}
export function clearFieldErrors(form) {
  if (!form || typeof form.querySelectorAll !== 'function') return;
  for (const input of form.querySelectorAll('[aria-invalid="true"]')) dropFieldError(input);
  for (const msg of form.querySelectorAll('.field-error')) msg.remove();
}
/* Puts an error on a field passed in (inline message, focus), for requiredText and wholeNumber. */
function flagField(input, msg) {
  if (!input || typeof input.setAttribute !== 'function') return;
  setFieldError(input, msg);
  if (typeof input.focus === 'function') input.focus();
}
/* A whole number in [min, max] from a form field, or an Error naming the field: an empty or
   out-of-range field is not replaced by a default (the browser's own validation normally stops
   the submit first; this covers the paths that skip it). With `input` (the field) the message is
   also shown under it (setFieldError) and the field takes focus. */
export function wholeNumber(fd, name, label, min, max, input = null) {
  const raw = String(fd.get(name) ?? '').trim();
  const v = Number(raw);
  if (raw === '' || !Number.isInteger(v) || v < min || v > max) {
    const msg = `${label}: enter a whole number from ${min} to ${max}.`;
    flagField(input, msg);
    throw new Error(msg);
  }
  return v;
}
/* The trimmed text of a required text field, or an Error that says what to do: `empty` when the
   field holds nothing but spaces (the browser's own required check lets spaces through), and the
   length and the limit when it is longer than `max`. With `input` (the field) the message is also
   shown under it (setFieldError, cleared by the next edit) and the field takes focus. */
export function requiredText(fd, name, { empty, max, noun }, input = null) {
  const text = String(fd.get(name) ?? '').trim();
  let msg = '';
  if (!text) msg = empty;
  else if (max && text.length > max) {
    msg = `The ${noun} is ${text.length.toLocaleString('en-US')} characters long; the limit is ${max.toLocaleString('en-US')}. Shorten it and try again.`;
  }
  if (!msg) return text;
  flagField(input, msg);
  throw new Error(msg);
}
/* A muted 'N / max characters' line for a textarea, shown once the text is longer than
   0.875 * max, so the limit is visible before the request is sent. The visible line is not a
   live region (it would be read out on every key press); a visually hidden line beside it
   announces only when the text comes near the limit or goes over it. Returns both in a wrapper
   with display: contents, so it adds no gap to the form. */
export function lengthCounter(textarea, max) {
  const line = el('p', { class: 'help char-count', hidden: true });
  const live = el('span', { class: 'sr-only', 'aria-live': 'polite' });
  const limit = max.toLocaleString('en-US');
  let state = 'ok';
  const sync = () => {
    const n = String(textarea.value || '').length;
    line.hidden = n <= max * 0.875;
    line.textContent = `${n.toLocaleString('en-US')} / ${limit} characters`;
    const next = n > max ? 'over' : (line.hidden ? 'ok' : 'near');
    if (next === state) return;
    state = next;
    live.textContent = next === 'over' ? `Over the ${limit}-character limit.`
      : (next === 'near' ? `Near the ${limit}-character limit.` : '');
  };
  textarea.addEventListener('input', sync);
  return el('div', { class: 'char-count-wrap' }, line, live);
}
export function submitOnEnter(textarea, form) {
  textarea.addEventListener('keydown', (e) => {
    if (e.isComposing || e.keyCode === 229) return;   // IME commit (Korean/Japanese/Chinese), not a submit
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey || !e.shiftKey)) {
      e.preventDefault();
      form.requestSubmit();
    }
  });
}
