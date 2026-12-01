/* Header status: the privacy chip, the sidebar footer (#nav-foot) and the corpus size from
   GET /health, plus what the page does while the server is not there.

   #corpus-size holds '<papers> papers', a separator ' · ' and '<passages> passages' as three
   spans (corpusParts), so styles.css can stack the counts on two lines in the sidebar and join
   them on one line on the top bar; its text reads as corpusSize() either way.

   loadHealth() fills the header. After each load it raises the document event 'health:update'
   (detail: the /health payload, or null when the server is not ready or the call failed);
   lastHealth() returns the same value. It also tells forms.js whether the server is ready
   (setServerState), so a form sent during the index build says it is waiting for the index.
   - 200: the chip from privacyView, except that a local model endpoint /health `endpoints`
     reports unreachable makes it a danger chip 'model server unreachable' (an external-egress
     chip keeps priority; the title names the URL).
   - 503 "indexing": chip 'indexing corpus…', #corpus-size '<stage> <done> of <total>' (the stage
     alone while it has no count) and the line FIRST_START at the foot of the sidebar, just above
     #nav-foot (so the links do not move); the load repeats every 3 s.
   - 401 (the server needs an API token and none was accepted): chip 'API token needed', no
     notice; the token form (api.js) is the way forward, and an accepted token reloads. The chip
     says the same as soon as the form opens ('api:token-needed').
   - another error status (a failed build, a bad setting): chip 'server error', and the server's
     message in the chip title and in the notice line (#notice) until a later load succeeds; the
     load repeats every PROBE_MS.
   - no answer at all: chip 'server unreachable' and the footer says so.
   Only the chip is a live region (index.html): the build count beside it is not announced.
   While the chip says 'connecting' (the first load) or 'indexing corpus…', the scan-rows
   animation stands just before the chip, from SCAN_DELAY_MS into the load on (20 px; it sits in
   the polite .status region beside the chip, aria-hidden and without text, so nothing of it is
   announced); it is only an activity mark (the stage and count are the text) and is destroyed
   when a load succeeds or fails with anything but 503 "indexing".

   Outage and restart (api.js raises 'api:unreachable' / 'api:reachable'; app.js shows and hides
   the banner from the same events):
   - while the server is unreachable, GET /livez is probed every 5 s; the banner's 'Try now'
     button (#banner-retry) probes at once;
   - when any call reaches the server again (a probe or a request of the user's), the notice
     'Reconnected to the server' shows for 3 s, the header reloads, and 'app:refresh' (detail: the
     visible screen's key) asks the router to refresh the screen showing, without a reload;
   - when api() sees a new X-Server-Started (the server restarted), the header reloads and the
     notice RESTARTED_NOTICE says so;
   - when the tab becomes visible again, /livez is probed once, so a restart or an outage while
     the tab was hidden is noticed;
   - any failed fetch ('api:unreachable') turns the chip to 'server unreachable' at once, and
     the footer says the server is not answering, until a load succeeds;
   - an API token accepted through the form ('api:authorized') reloads the header and the screen
     showing. */
import { $, el, int, showNotice, animHosts } from './dom.js';
import { api } from './api.js';
import { setServerState, SCAN_DELAY_MS } from './forms.js';
import { mountAnim } from './anim.js';

// ---------- header: health ----------
let last = null;
let retry = null;
let inflight = false;
let down = false;            // the last api() call found no server
let restartPending = false;  // show RESTARTED_NOTICE when the running load finishes
let dismissError = null;     // clears the server-error notice
let errorText = '';          // the server-error notice showing
let tokenNeeded = false;     // the last /health load was refused for want of an API token
const RETRY_MS = 3000;
export const PROBE_MS = 5000;
export const RECONNECTED_NOTICE = 'Reconnected to the server';
export const RESTARTED_NOTICE = 'The server restarted; settings and corpus shown here were refreshed.';
export const FIRST_START = 'The first start builds the search index and takes about a minute. Later starts reuse it.';
export const UNREACHABLE_CHIP = 'server unreachable';
export const UNREACHABLE_FOOT = 'The server is not answering. This page loads nothing from the internet.';
export const TOKEN_CHIP = 'API token needed';
export const TOKEN_CHIP_TITLE = 'This server needs an API token. Enter it in the form at the top of the page.';
export const lastHealth = () => last;
/* True while the last /health load was refused with 401 (no API token accepted). */
export const needsToken = () => tokenNeeded;
const FOOT_TAIL = 'This page loads nothing from the internet.';

/* The sides of a /health privacy object that send data off this machine, in words. */
export function egressSides(p) {
  const sides = [];
  if (p.llm_external) sides.push('LLM');
  if (p.embed_external) sides.push('embeddings');
  if (p.store_external) sides.push('vector store');
  // An older server sends only `external` (the LLM side): name it rather than nothing.
  if (p.external && !sides.length) sides.push('LLM');
  return sides;
}
/* "verify=llm" when the effective value is what was asked for, else "verify=stub (requested llm)". */
const effective = (name, value, requested) =>
  `${name}=${value || '?'}` + (requested && value && requested !== value ? ` (requested ${requested})` : '');

/* Chip class and text, title and footer sentence for a /health privacy object. */
export function privacyView(p) {
  const title = [`llm=${p.llm || '?'}`, `embed=${p.embed || '?'}`, effective('verify', p.verify, p.verify_requested),
    effective('rerank', p.rerank, p.rerank_requested) + (p.rerank_error ? ` [${p.rerank_error}]` : ''),
    `sim=${p.sim || '?'}`].join(' ');
  if (p.external) {
    const sides = egressSides(p).join(', ');
    return { cls: 'chip-danger', text: `external ${sides} — data leaves this machine`, title,
      foot: `Data leaves this machine: ${sides}.` };
  }
  if (p.llm === 'stub' && (p.embed === 'stub' || !p.embed)) {
    return { cls: 'chip-muted', text: 'demo mode (no model)', title,
      foot: 'Demo mode: no language model is connected, and nothing leaves this machine.' };
  }
  return { cls: 'chip-ok', text: 'local models', title, foot: 'Runs on self-hosted models.' };
}

// ---------- model endpoints (/health `endpoints`, local endpoints only) ----------
const ENDPOINT_NAMES = { llm: 'the language model', embed: 'the embedding model' };
/* [{ name, which, url, error }] for each endpoint a /health payload reports unreachable. */
export function unreachableEndpoints(h) {
  const eps = h && h.endpoints && typeof h.endpoints === 'object' ? h.endpoints : {};
  return Object.entries(eps)
    .filter(([, e]) => e && e.reachable === false)
    .map(([name, e]) => ({ name, which: ENDPOINT_NAMES[name] || `the ${name} endpoint`, url: String(e.url || ''), error: String(e.error || '') }));
}
const reachText = (ends) => ends.map((e) => (e.url ? `${e.which} at ${e.url}` : e.which)).join(' and ');
/* privacyView, with the model-server state of a /health payload laid over it: a danger chip
   'model server unreachable' when a local endpoint is down. An external-egress chip keeps
   priority (where data goes matters more), and its title still names the endpoint. */
export function headerView(h) {
  const v = privacyView((h && h.privacy) || {});
  const ends = unreachableEndpoints(h);
  if (!ends.length) return v;
  const note = `Cannot reach ${reachText(ends)}` + (ends.some((e) => e.error) ? ` (${ends.map((e) => e.error).filter(Boolean).join(', ')})` : '') + '.';
  if (v.cls === 'chip-danger') return { ...v, title: `${v.title} | ${note}` };
  return { ...v, cls: 'chip-danger', text: 'model server unreachable', title: `${note} ${v.title}` };
}
/* The body of the 'Ran degraded' warning for an answer: names the endpoint the last /health
   reported unreachable, else the general sentence. */
export const DEGRADED_GENERAL = 'A model or retriever fell back during this answer. Treat it as low-confidence.';
export function degradedMessage(h = last) {
  const ends = unreachableEndpoints(h);
  if (!ends.length) return DEGRADED_GENERAL;
  return `Could not reach ${reachText(ends)}. The answer fell back to quoted passages; treat it as low-confidence.`;
}

/* '<stage> <done> of <total>' for an indexing body, the stage alone while it has no count. */
export function buildProgress(b) {
  const stage = (b && b.stage) || 'starting';
  return b && b.total > 0 ? `${stage} ${int(b.done || 0)} of ${int(b.total)}` : stage;
}
/* The muted FIRST_START line just above #nav-foot (else after #corpus-size), created on first
   use; null without either. */
function firstStartLine(show) {
  let line = $('#first-start');
  if (!line && show) {
    const foot = $('#nav-foot');
    const anchor = $('#corpus-size');
    if (!foot && !anchor) return null;
    line = el('p', { id: 'first-start', class: 'muted', text: FIRST_START });
    if (foot) foot.before(line); else anchor.after(line);
  }
  if (line) line.hidden = !show;
  return line;
}
function clearError() {
  if (dismissError) { dismissError(); dismissError = null; }
}
/* The activity mark beside the chip: startScan() schedules it once (a load that answers within
   SCAN_DELAY_MS never shows it), stopScan() cancels or destroys it. */
let scan = null;              // { timer, host, handle }
function startScan(chipNode) {
  if (scan || !chipNode || !chipNode.parentNode) return;
  const s = { timer: null, host: null, handle: null };
  s.timer = setTimeout(() => {
    s.timer = null;
    if (scan !== s || !chipNode.parentNode) return;
    [s.host] = animHosts(1, 20);
    chipNode.before(s.host);
    s.handle = mountAnim(s.host, 'scan-rows', { loop: true });
  }, SCAN_DELAY_MS);
  scan = s;
}
function stopScan() {
  const s = scan;
  if (!s) return;
  scan = null;
  clearTimeout(s.timer);
  if (s.handle) s.handle.destroy();
  if (s.host) s.host.remove();
}
const PENDING_CHIP = /^(connecting|indexing corpus)/;

export async function loadHealth() {
  const chipNode = $('#status-chip');
  const corpusNode = $('#corpus-size');
  const footNode = $('#nav-foot');
  clearTimeout(retry);
  retry = null;
  inflight = true;
  if (chipNode && PENDING_CHIP.test(chipNode.textContent)) startScan(chipNode);
  try {
    const h = await api('/health');
    stopScan();
    last = h;
    tokenNeeded = false;
    setServerState(true);
    firstStartLine(false);
    clearError();
    const v = headerView(h);
    chipNode.className = 'chip ' + v.cls;
    chipNode.textContent = v.text;
    chipNode.title = v.title;
    if (footNode) footNode.textContent = `${v.foot} ${FOOT_TAIL}`;
    corpusNode.replaceChildren(...corpusParts(h).map((t, i) => el('span', { class: i === 1 ? 'sep' : null, text: t })));
  } catch (err) {
    last = null;
    tokenNeeded = err.status === 401;
    corpusNode.textContent = '';
    chipNode.title = err.status ? err.message : '';
    if (err.status === 503) {                 // the server is up and still indexing the corpus
      const body = err.body || {};
      setServerState(false, body.stage || 'starting');
      chipNode.className = 'chip chip-muted';
      chipNode.textContent = 'indexing corpus…';
      chipNode.title = 'The server is building its search index.';
      corpusNode.textContent = buildProgress(body);
      firstStartLine(true);
      startScan(chipNode);                    // kept across the repeated loads of the build
      retry = setTimeout(loadHealth, RETRY_MS);
    } else if (err.status === 401) {          // no API token accepted: the token form is the way on
      stopScan();
      setServerState(true);
      firstStartLine(false);
      chipNode.className = 'chip chip-warn';
      chipNode.textContent = TOKEN_CHIP;
      chipNode.title = TOKEN_CHIP_TITLE;
    } else if (err.status) {                  // the server answered with an error (e.g. a bad setting)
      stopScan();
      setServerState(true);                   // not building: a request runs (and may retry the build)
      firstStartLine(false);
      chipNode.className = 'chip chip-danger';
      chipNode.textContent = 'server error';
      const text = `Server error: ${err.message}`;
      if (!dismissError || errorText !== text) {   // a repeated load with the same error is not announced again
        clearError();
        errorText = text;
        dismissError = showNotice(text);
      }
      retry = setTimeout(loadHealth, PROBE_MS);
    } else {                                  // status 0: fetch itself failed
      stopScan();
      firstStartLine(false);
      showUnreachable();
    }
  } finally {
    inflight = false;
  }
  if (restartPending) {
    restartPending = false;
    showNotice(RESTARTED_NOTICE);
  }
  document.dispatchEvent(new CustomEvent('health:update', { detail: last }));
}

/* '<papers> papers · <passages> passages' for a ready /health body; the second count is left out
   when it equals the first (one passage per paper, as in a titles-and-abstracts corpus).
   corpusParts gives the pieces: [papers], [passages] or [papers, ' · ', passages]. */
export function corpusParts(h) {
  const papers = h && h.corpus && h.corpus.papers;
  const chunks = (h && h.corpus && h.corpus.chunks) != null ? h.corpus.chunks : h && h.chunks;
  if (papers != null && (chunks == null || chunks === papers)) return [`${int(papers)} papers`];
  return papers != null ? [`${int(papers)} papers`, ' · ', `${int(chunks)} passages`] : [`${int(chunks)} passages`];
}
export const corpusSize = (h) => corpusParts(h).join('');
function showUnreachable() {
  const chipNode = $('#status-chip');
  const footNode = $('#nav-foot');
  if (chipNode) {
    chipNode.className = 'chip chip-danger';
    chipNode.textContent = UNREACHABLE_CHIP;
    chipNode.title = 'The server did not answer the last request.';
  }
  if (footNode) footNode.textContent = UNREACHABLE_FOOT;
}

// ---------- outage, recovery and restart ----------
let probeTimer = null;
let probing = false;
/* One GET /livez through api(), which raises 'api:reachable' or 'api:unreachable' (and notices a
   changed X-Server-Started); its answer itself is not needed. */
export function probeServer() {
  if (probing) return Promise.resolve();
  probing = true;
  return api('/livez').catch(() => {}).finally(() => { probing = false; });
}
function stopProbe() {
  clearInterval(probeTimer);
  probeTimer = null;
}
/* The key of the screen showing (app.js marks each screen with data-screen), or null. */
function visibleScreen() {
  for (const node of document.querySelectorAll('.screen')) if (!node.hidden) return node.dataset.screen || null;
  return null;
}
document.addEventListener('api:unreachable', () => {
  down = true;
  showUnreachable();
  if (!probeTimer) probeTimer = setInterval(probeServer, PROBE_MS);
});
document.addEventListener('api:reachable', (e) => {
  const restarted = Boolean(e.detail && e.detail.restarted);
  const recovered = down;
  if (!recovered && !restarted) return;
  down = false;
  stopProbe();
  if (restarted) restartPending = true;
  if (recovered) {
    showNotice(RECONNECTED_NOTICE, { timeout: 3000 });
    document.dispatchEvent(new CustomEvent('app:refresh', { detail: visibleScreen() }));
  }
  if (!inflight) loadHealth();      // a /health call in flight already reports the new state
});
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible') probeServer();
});
/* The banner's 'Try now': one probe at once instead of waiting for the next 5 s tick. The
   button is disabled while the probe runs. */
const retryButton = $('#banner-retry');
if (retryButton) {
  retryButton.addEventListener('click', () => {
    retryButton.disabled = true;
    probeServer().finally(() => { retryButton.disabled = false; });
  });
}
/* api.js opened the token form: say so in the chip at once. */
document.addEventListener('api:token-needed', () => {
  const chipNode = $('#status-chip');
  if (!chipNode) return;
  chipNode.className = 'chip chip-warn';
  chipNode.textContent = TOKEN_CHIP;
  chipNode.title = TOKEN_CHIP_TITLE;
});
document.addEventListener('api:authorized', () => {
  if (!inflight) loadHealth();
  document.dispatchEvent(new CustomEvent('app:refresh', { detail: visibleScreen() }));
});
