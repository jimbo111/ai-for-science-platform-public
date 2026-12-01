/* JSON calls to the server. api() raises the document events 'api:unreachable' (fetch failed) and
   'api:reachable' (the server answered); app.js connects them to setUnreachable, the banner toggle,
   and health.js to its outage probe and reload.

   Server restarts: every response carries X-Server-Started (the server's start time). api()
   remembers the last value it saw; when a later response carries a different one, that
   response's 'api:reachable' has detail { restarted: true } (otherwise the detail is null).
   serverStarted() returns the remembered value ('' before any response carried one).

   API token (AISCI_API_TOKEN on the server): api() sends the token kept in sessionStorage (per tab)
   as 'Authorization: Bearer <token>'. On a 401 it asks for the token with a small form in
   index.html's #auth box (requests that get a 401 meanwhile wait for the same answer), stores it
   and retries the request; a token the server refuses is forgotten and the form asks again ('The
   API token was not accepted'), for as long as the user keeps entering one. Cancelling the form
   throws the 401 as an ApiError and leaves a way back without a reload: the #notice line says a
   token is needed, with an 'Enter token' button that runs reopenToken() (the form again; a token
   entered there is tried on GET /health). When a token is accepted after the form was shown,
   api() raises 'api:authorized' (health.js reloads the header and the screen showing). Opening
   the form raises 'api:token-needed' (health.js sets the chip to 'API token needed'). The
   sentence before the field is the field's label. The form gives focus back to the element that
   had it before.

   api(path, body, { signal }) passes an AbortSignal to fetch. An aborted request rejects with
   fetch's own AbortError and raises neither event: stopping is not the server being unreachable.

   Errors are ApiError(message, status, body): status 0 when fetch failed, and body the parsed
   JSON of an error response (null when it had none), e.g. the progress fields of /health's 503.
   Error messages (describeError): the server's detail when it sent one (an empty one is replaced
   by the status line); for an HTML body (a proxy or gateway error page) the page's <title> text
   instead of its markup; and for 401, 413, 429, 502, 503 and 504 one sentence on what to do next
   (for 429 only when the server sent no detail of its own). A failed fetch is UNREACHABLE. */
import { $, el, showNotice } from './dom.js';

// ---------- API ----------
export class ApiError extends Error {
  constructor(message, status, body = null) { super(message); this.status = status; this.body = body; }
}

export const UNREACHABLE = 'Could not reach the server, so this request was not answered. '
  + 'Check that the server is running, then send it again.';
const NEXT_STEP = {
  401: 'The server needs an API token. Select Enter token at the top of the page to enter it.',
  413: 'The request is too large for the server; shorten it and try again.',
  429: 'The server is busy with other requests; wait a moment and try again.',
  502: 'A proxy in front of the server got no answer from it; check that the server is running, then try again.',
  503: 'The server is not available right now; check that it is running, then try again.',
  504: 'A proxy in front of the server timed out waiting for it; try again, or check the server if it keeps happening.',
};
/* The text of an HTML page's <title>, or '' when there is none (no parser: a regex, the five
   common named entities and numeric ones, which is all a proxy error page needs). One pass, so
   '&amp;lt;' stays '&lt;'. A numeric entity that is not a valid code point becomes U+FFFD. */
const ENTITY = { lt: '<', gt: '>', quot: '"', amp: '&', apos: "'" };
function codePoint(n) {
  return Number.isInteger(n) && n > 0 && n <= 0x10FFFF && !(n >= 0xD800 && n <= 0xDFFF)
    ? String.fromCodePoint(n) : '\uFFFD';
}
export function htmlTitle(text) {
  const m = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(String(text || ''));
  if (!m) return '';
  return m[1].replace(/<[^>]*>/g, '')
    .replace(/&(?:#(\d{1,8})|#[xX]([0-9a-fA-F]{1,8})|(lt|gt|quot|amp|apos));/g, (_, dec, hex, name) =>
      (name ? ENTITY[name] : codePoint(dec ? parseInt(dec, 10) : parseInt(hex, 16))))
    .replace(/\s+/g, ' ').trim();
}
function looksLikeHtml(text, res) {
  const type = res && res.headers && typeof res.headers.get === 'function' ? res.headers.get('content-type') || '' : '';
  return /text\/html/i.test(type) || /^\s*<(!doctype|html|head|body)\b/i.test(String(text || ''));
}
function baseMessage(data, text, res) {
  const d = data && data.detail;
  if (typeof d === 'string') return d;
  if (Array.isArray(d)) {
    return d.map((x) => ((x.loc || []).slice(1).join('.') + (x.loc ? ': ' : '') + (x.msg || ''))).join('; ');
  }
  if (data && typeof data.error === 'string') return data.error;
  if (text && looksLikeHtml(text, res)) return htmlTitle(text) || `${res.status} ${res.statusText}`.trim();
  if (text) return text.slice(0, 300);
  return `${res.status} ${res.statusText}`.trim();
}
export function describeError(data, text, res) {
  // An empty detail (e.g. {"detail": ""}) says nothing: the status line stands in for it.
  const base = baseMessage(data, text, res);
  const msg = base.trim() ? base : (res ? `${res.status} ${res.statusText || ''}`.trim() : '');
  const ownDetail = data && typeof data.detail === 'string' && data.detail.trim();
  const hint = res && !(res.status === 429 && ownDetail) && NEXT_STEP[res.status];
  if (!hint) return msg;
  if (!msg) return hint;
  return msg + (/[.!?]$/.test(msg) ? ' ' : '. ') + hint;
}

// ---------- server start time (X-Server-Started) ----------
let started = '';
export const serverStarted = () => started;
/* Remembers the response's X-Server-Started; true when it differs from the one remembered before. */
function noteStart(res) {
  const value = res && res.headers && typeof res.headers.get === 'function' ? res.headers.get('x-server-started') : null;
  if (!value) return false;             // an older server, or a proxy page: nothing to compare
  const changed = Boolean(started) && value !== started;
  started = value;
  return changed;
}

// ---------- token ----------
const TOKEN_KEY = 'aiscience-api-token';
let memToken = '';            // used when sessionStorage is unavailable (it can throw)
function readToken() {
  try { return sessionStorage.getItem(TOKEN_KEY) || ''; } catch { return memToken; }
}
function storeToken(token) {
  memToken = token;
  try { if (token) sessionStorage.setItem(TOKEN_KEY, token); else sessionStorage.removeItem(TOKEN_KEY); } catch { /* memToken holds it */ }
}
let asking = null;            // the pending token question, shared by every request that got a 401
export const TOKEN_PROMPT = 'This server needs an API token (AISCI_API_TOKEN):';
export const TOKEN_REFUSED = 'The API token was not accepted. Enter it again:';
export const TOKEN_CANCELLED = 'This server needs an API token; requests are refused without one.';
/* Shows the token form in #auth and resolves with the entered token ('' when cancelled or when the
   page has no #auth box). */
function askToken(refused) {
  if (asking) return asking;
  asking = new Promise((resolve) => {
    const box = $('#auth');
    if (!box) { resolve(''); return; }
    const before = document.activeElement;
    const done = (token) => {
      const hadFocus = box.contains(document.activeElement);
      box.replaceChildren(); box.hidden = true; asking = null;
      if (hadFocus) {
        // back to where focus was, else to the visible screen's heading (never <body>)
        const screen = [...document.querySelectorAll('.screen')].find((n) => !n.hidden);
        const back = before && before !== document.body && before.isConnected ? before
          : (screen && screen.querySelector('h1')) || $('#main');
        if (back && typeof back.focus === 'function') back.focus({ preventScroll: true });
      }
      resolve(token);
    };
    const input = el('input', { type: 'password', name: 'token', id: 'auth-token', autocomplete: 'off', required: true });
    const form = el('form', { class: 'row' },
      el('label', { for: 'auth-token', class: refused ? 'auth-refused' : null, text: refused ? TOKEN_REFUSED : TOKEN_PROMPT }),
      input, el('button', { type: 'submit', class: 'primary', text: 'Use token' }),
      el('button', { type: 'button', class: 'link', text: 'Cancel', onclick: () => {
        done('');
        showNotice(TOKEN_CANCELLED, { action: { label: 'Enter token', onclick: reopenToken } });
      } }));
    form.addEventListener('submit', (e) => {
      e.preventDefault();
      const token = input.value.trim();
      if (token) done(token);
    });
    box.replaceChildren(form);
    box.hidden = false;
    document.dispatchEvent(new CustomEvent('api:token-needed'));
    input.focus();
  });
  return asking;
}
/* The token form again after a Cancel: a token entered is stored and tried on GET /health, which
   raises 'api:authorized' when the server accepts it (and asks again when it does not). */
export function reopenToken() {
  return askToken(false).then((token) => {
    if (!token) return null;
    storeToken(token);
    return request('/health', undefined, null, true).catch(() => null);
  });
}

async function request(path, body, signal, asked) {
  const headers = body === undefined ? {} : { 'Content-Type': 'application/json' };
  const token = readToken();
  if (token) headers.Authorization = 'Bearer ' + token;
  const init = body === undefined ? { headers } : { method: 'POST', headers, body: JSON.stringify(body) };
  if (signal) init.signal = signal;
  let res;
  try {
    res = await fetch(path, init);
  } catch (err) {
    if (signal && signal.aborted) throw err;                 // stopped by the caller, not a network failure
    document.dispatchEvent(new CustomEvent('api:unreachable'));
    throw new ApiError(UNREACHABLE, 0);
  }
  const restarted = noteStart(res);
  document.dispatchEvent(new CustomEvent('api:reachable', { detail: restarted ? { restarted: true } : null }));
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch (_) { data = null; }
  if (res.status === 401) {
    if (token && readToken() === token) storeToken('');      // the server refused this token
    const stored = readToken();
    if (stored && stored !== token) return request(path, body, signal, asked);   // another request stored a new one meanwhile
    const fresh = await askToken(Boolean(token));
    if (fresh) {
      storeToken(fresh);
      return request(path, body, signal, true);
    }
  }
  if (res.ok && asked && token) document.dispatchEvent(new CustomEvent('api:authorized'));
  if (!res.ok) throw new ApiError(describeError(data, text, res), res.status, data);
  return data;
}

export function api(path, body, { signal } = {}) { return request(path, body, signal, false); }

/* Shows or hides the 'API unreachable' banner; app.js calls it from the two events above. */
export function setUnreachable(on) { $('#banner').hidden = !on; }
