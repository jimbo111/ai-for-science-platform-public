/* DOM and formatting helpers shared by every screen. el() sets text through textContent only, so
   nothing the API returns can inject markup. Imports nothing. */

export const $ = (sel, root = document) => root.querySelector(sel);
/* prefers-reduced-motion: reducedMotion is the setting when this module loaded (kept for the
   importers that read it once); prefersReducedMotion() reads it live, so a change of the setting
   applies without a reload. */
const motionMq = window.matchMedia('(prefers-reduced-motion: reduce)');
export const reducedMotion = motionMq.matches;
export const prefersReducedMotion = () => motionMq.matches;
// ---------- DOM helper: el(tag, attrs, ...children) builds nodes with textContent only ----------
// Corpus URLs are data from the network: only an absolute http(s) URL becomes a link. Nothing is
// resolved against the page, so an empty or relative url ('' or 'papers/x.pdf') is not a link to
// this app, and javascript: or data: never is.
export function safeHref(u) {
  const s = typeof u === 'string' ? u.trim() : '';
  if (!/^https?:\/\//i.test(s)) return '';
  try { return new URL(s).href; } catch { return ''; }
}

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k === 'style') node.style.cssText = v;          // CSSOM, allowed under the CSP
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}
/* A link that opens in a new tab. The visually hidden suffix tells a screen-reader user so before
   they follow it (.sr-only in styles.css). */
export const NEW_TAB = ' (opens in new tab)';
export const newTabNote = () => el('span', { class: 'sr-only', text: NEW_TAB });
export const extLink = (href, text, attrs = {}) =>
  el('a', { ...attrs, href, target: '_blank', rel: 'noopener noreferrer' }, text, newTabNote());
/* An arXiv identifier, new style ('2401.01234', optionally 'v2') or old style ('hep-th/9901001');
   hypothesize.js and ledger.js link a bare one to its arxiv.org abstract page. */
export const ARXIV_ID = /^(\d{4}\.\d{4,5}(v\d+)?|[a-z-]+(\.[A-Z]{2})?\/\d{7}(v\d+)?)$/;
// ---------- formatting (one precision rule: two decimals; p-values and /10 relevance are the exceptions) ----------
export const isNum = (x) => typeof x === 'number' && isFinite(x);
export const num = (x) => (isNum(x) ? x.toFixed(2) : '—');
export const pct = (x) => (isNum(x) ? Math.round(x * 100) + '%' : '—');
export const int = (x) => (typeof x === 'number' ? x.toLocaleString() : (x == null ? '—' : String(x)));
export const rel10 = (x) => (isNum(x) ? `${x.toFixed(1)}/10` : '—');
export function pval(p) {
  if (!isNum(p)) return '—';
  return p < 0.001 ? '<0.001' : p.toFixed(3);
}
export function toMs(t) {
  if (typeof t === 'number') return t > 1e12 ? t : t * 1000;
  if (typeof t === 'string') { const ms = Date.parse(t); return isNaN(ms) ? null : ms; }
  return null;
}
export function elapsed(ms) {
  if (ms == null || ms < 0) return '—';
  const s = Math.floor(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}
const ACRONYMS = { llm: 'LLM', ml: 'ML', cs: 'CS', ai: 'AI', nlp: 'NLP', rl: 'RL' };
export const fixAcronyms = (s) => String(s).replace(/\b[a-z]{2,3}\b/gi, (w) => ACRONYMS[w.toLowerCase()] || w);
export const humanise = (id) => fixAcronyms(String(id).replace(/^\d+[_-]/, '').replace(/[_-]+/g, ' ').replace(/^\w/, (c) => c.toUpperCase()));
export const stripDocRefs = (s) => String(s).replace(/\s*\(\d+ §[^)]*\)/g, '');
/* A paper title as plain text: simple LaTeX markup from the metadata is removed
   ('\\textbf{\\textsc{HepUKE}}: ...' reads 'HepUKE: ...', '$\\alpha$' reads 'alpha'). */
export function plainTitle(t) {
  let s = String(t == null ? '' : t);
  for (let i = 0; i < 4 && /\\[a-zA-Z]+\s*\{[^{}]*\}/.test(s); i += 1) s = s.replace(/\\[a-zA-Z]+\s*\{([^{}]*)\}/g, '$1');
  return s.replace(/\$([^$]*)\$/g, '$1').replace(/\\([a-zA-Z]+)/g, '$1').replace(/\s+/g, ' ').trim();
}
// ---------- shared pieces ----------
/* An error box: a bold 'Error:' lead (the notice title, in the danger colour) and the message. */
export const errorBox = (msg) => el('div', { class: 'error', role: 'alert' }, el('b', { text: 'Error:' }), ' ', msg);
/* An empty-state box. With `anim`, a function that mounts an animation into the host it is given
   (e.g. results.js animOnce), the box starts with a 48 px animation host (animHosts) and the
   message goes in a span beside it; without one the box is just the message, as it always was. */
export function emptyBox(msg, anim) {
  if (typeof anim !== 'function') return el('div', { class: 'empty' }, msg);
  const [host] = animHosts(1, 48);
  const box = el('div', { class: 'empty' }, host, el('span', {}, msg));
  anim(host);
  return box;
}
export const pendingText = (msg) => el('span', { class: 'pending', role: 'status' }, msg);
/* Badge text for claim and job statuses, one vocabulary across screens: 'refuted' means a failed
   held-out replication (not a verdict that the claim is false), 'designed' is pre-registered and
   untested, 'supported' passed its first test and waits for held-out replication, a job being
   cancelled is 'stopping'. The class stays st-<status>; a status not listed
   here prints as it is. */
export const STATUS_LABELS = {
  refuted: 'refuted (did not replicate)',
  supported: 'supported (awaiting replication)',
  designed: 'designed (awaiting test)',
  cancelling: 'stopping',
  interrupted: 'interrupted',
};
export const statusLabel = (status) => (Object.hasOwn(STATUS_LABELS, status) ? STATUS_LABELS[status] : status);
export const badge = (status) => el('span', { class: `chip st-${status}` }, statusLabel(status));
export const chip = (text, kind = '') => el('span', { class: `chip ${kind}` }, text);
/* The oracle that scored a claim, as the one oracle label used on every screen: a round pill
   (class 'chip oracle', plus 'chip-warn' for the placeholder, pseudo-random oracle) whose text is a
   short name for the oracle's kind (ORACLE_SHORT, kept in step with surface.ORACLE_LABELS on the
   server), else the oracle's name, else its kind, else 'unknown oracle'. The full label, when the
   payload has one, is the pill's title and its aria-description, so assistive technology reads it
   without the tooltip. Null without an oracle object. */
export const ORACLE_SHORT = {
  placeholder: 'placeholder oracle',
  benchmark: 'benchmark function',
  heuristic: 'sequence heuristic',
  cheminformatics: 'computed descriptors',
  physics: 'structure-based score',
  cryptanalysis: 'attack-configuration proxy',
};
export function oracleText(oracle) {
  if (!oracle || typeof oracle !== 'object') return '';
  const kind = typeof oracle.kind === 'string' ? oracle.kind : '';
  if (kind && Object.hasOwn(ORACLE_SHORT, kind)) return ORACLE_SHORT[kind];
  return String(oracle.name || (kind && kind !== 'unknown' ? kind : '') || 'unknown oracle');
}
export function oracleChip(oracle) {
  if (!oracle || typeof oracle !== 'object') return null;
  const title = oracle.label ? String(oracle.label) : null;
  const cls = oracle.kind === 'placeholder' ? 'chip oracle chip-warn' : 'chip oracle';
  return el('span', { class: cls, title, 'aria-description': title }, oracleText(oracle));
}
/* The `writer` the server reports for an answer or hypothesis set quoted from the passages, not
   written by a model (ask.js and hypothesize.js re-export it). */
export const EXTRACTIVE_STUB = 'extractive-stub';
/* The notice shown at the top of Ask and Hypothesize while no language model is connected
   (/health privacy.llm is 'stub'); null otherwise, and null once dismissed in this browser tab.
   `screen` is 'ask' or 'hypothesize' (the second sentence names what that screen produces).
   With `titlesOnly` (/health corpus.titles_only: the corpus has no abstracts, as in the public
   copy) a sentence says what that means on the screen. It is a neutral standing note (class
   'warning note'): amber is kept for what changes how a result on screen should be read. One
   dismissal hides it on every screen for the rest of the tab session: it lives in sessionStorage;
   storage that is blocked or full only means the notice comes back on the next render. Dismiss
   moves focus to the screen's h1, so focus does not fall to the page body. The last sentence
   (DEMO_CONNECT) is a span of its own, span.demo-connect, which phones hide. */
export const DEMO_NOTICE_KEY = 'aisci.demoNoticeDismissed';
export const DEMO_LEAD = 'Demo mode: no language model is connected.';
export const DEMO_WHAT = {
  ask: 'Answers are sentences copied from the papers, not written text.',
  hypothesize: 'Hypotheses are built from sentences copied from the papers.',
};
export const TITLES_ONLY_NOTE = {
  ask: 'This copy of the corpus has titles only (no abstracts), so answers list matching paper titles.',
  hypothesize: 'This copy of the corpus has titles only (no abstracts), so there are no passages to build hypotheses from '
    + 'without a language model.',
};
export const DEMO_CONNECT = 'To connect a model, see "Connect a local model (Ollama)" in phase0/README.md.';
export const demoNoticeText = (screen = 'ask', titlesOnly = false) => [DEMO_LEAD, DEMO_WHAT[screen] || DEMO_WHAT.ask,
  titlesOnly ? TITLES_ONLY_NOTE[screen] || TITLES_ONLY_NOTE.ask : '', DEMO_CONNECT].filter(Boolean).join(' ');
export const DEMO_NOTICE = demoNoticeText('ask');
export function demoModeNotice(privacy, { screen = 'ask', titlesOnly = false } = {}) {
  if (!privacy || privacy.llm !== 'stub') return null;
  try { if (sessionStorage.getItem(DEMO_NOTICE_KEY)) return null; } catch { /* storage blocked: show it */ }
  const box = el('div', { class: 'warning note demo-notice', role: 'note' });
  const dismiss = el('button', { type: 'button', class: 'link', text: 'Dismiss' });
  dismiss.addEventListener('click', () => {
    try { sessionStorage.setItem(DEMO_NOTICE_KEY, '1'); } catch { /* not remembered; still hide it */ }
    const screenNode = box.closest ? box.closest('.screen') : null;
    const h1 = screenNode ? screenNode.querySelector('h1') : null;
    box.remove();
    if (h1) h1.focus({ preventScroll: true });
  });
  // The connect-a-model sentence is its own span: phones hide it (styles.css; About says the same).
  const lead = demoNoticeText(screen, titlesOnly).slice(0, -DEMO_CONNECT.length).trimEnd();
  box.append(el('span', { text: lead }), ' ', el('span', { class: 'demo-connect', text: DEMO_CONNECT }), ' ', dismiss);
  return box;
}

// ---------- hosts for the decorative animations (js/anim.js mounts into them) ----------
/* `count` hosts for a mountAnim call each: aria-hidden spans of class 'lx lx-<size>' (20, 24, 48 or
   96, sized in styles.css). They stay hidden until an animation has drawn into one of them, and hosts
   made together are shown together (a counts strip keeps its empty boxes in line with the drawn
   ones), so a page whose player or animation file did not load looks as it did without
   animations. Every meaning stays in the text beside a host. */
export function animHosts(count, size) {
  const hosts = Array.from({ length: count }, () => el('span', { class: `lx lx-${size}`, 'aria-hidden': 'true', hidden: true }));
  const sync = () => {
    const drawn = hosts.some((h) => h.firstChild);
    for (const h of hosts) h.hidden = !drawn;
  };
  if (typeof MutationObserver === 'function') {
    const mo = new MutationObserver(sync);
    for (const h of hosts) mo.observe(h, { childList: true });
  }
  return hosts;
}
/* Animations inside rendered content (an empty box, a counts strip) are recorded with keepAnim
   (host, handle) and destroyed with dropAnims(root), which a view calls before it replaces root's
   children. A recorded host that was in the page at an earlier keepAnim or dropAnims call and is no
   longer in it is destroyed at the next one, so content replaced by code that does not call
   dropAnims keeps no player. Returns the handle. */
const kept = new Set();       // { host, handle, seen }
function sweep() {
  for (const k of kept) {
    if (k.host.isConnected) k.seen = true;
    else if (k.seen) { kept.delete(k); k.handle.destroy(); }
  }
}
export function keepAnim(host, handle) {
  sweep();
  if (host && handle) kept.add({ host, handle, seen: host.isConnected });
  return handle;
}
export function dropAnims(root) {
  for (const k of kept) {
    if (root && root.contains(k.host)) { kept.delete(k); k.handle.destroy(); }
  }
  sweep();
}

// The h1 takes programmatic focus (tabindex -1): the router and the skip link move focus to it.
export function screenHead(title, blurb) {
  return el('div', { class: 'screen-head' }, el('h1', { text: title, tabindex: -1 }), blurb && el('p', { text: blurb }));
}
/* The one-line status notice above #main (index.html's #notice, role=status). A new notice replaces
   the one showing. With timeout (ms) > 0 it clears itself. With action ({ label, onclick }) a
   link button before Dismiss runs onclick and clears the notice. Returns dismiss(), which clears
   this notice and is a no-op once another notice has replaced it. */
let noticeSeq = 0;
let noticeTimer = null;
export function showNotice(text, { timeout = 0, action = null } = {}) {
  const box = $('#notice');
  if (!box) return () => {};
  const seq = ++noticeSeq;
  clearTimeout(noticeTimer);
  const dismiss = () => {
    if (seq !== noticeSeq) return;
    clearTimeout(noticeTimer);
    const hadFocus = box.contains(document.activeElement);
    box.replaceChildren();
    box.hidden = true;
    if (hadFocus) $('#main').focus({ preventScroll: true });   // do not drop focus onto <body>
  };
  const act = action && action.label ? [el('button', { type: 'button', class: 'link',
    onclick: () => { dismiss(); if (typeof action.onclick === 'function') action.onclick(); } }, action.label), ' '] : [];
  box.replaceChildren(el('span', { text }), ' ', ...act, el('button', { type: 'button', class: 'link', onclick: dismiss }, 'Dismiss'));
  box.hidden = false;
  if (timeout > 0) noticeTimer = setTimeout(dismiss, timeout);
  return dismiss;
}
export function section(title, ...body) {
  return el('section', { class: 'section' }, el('div', { class: 'section-head' }, el('h2', { text: title })), ...body);
}
export function field(label, input, cls = '') {
  return el('label', { class: 'field ' + cls }, el('span', { text: label }), input);
}
export function numberInput(name, value, extra = {}) {
  return el('input', { type: 'number', name, value, ...extra });
}
/* A table in a scrolling wrapper. The wrapper is a named region; label names it, and without one
   the column labels do. It is focusable (tabindex 0) so a keyboard user can scroll a wide table,
   but only while it is wider than its box (scrollableTabStop): a table that fits adds no tab
   stop. Header cells carry scope="col". A column's `cls` is added to its cells (e.g. 'nowrap',
   'wide' in styles.css). Every body cell carries data-label (its column's label, '' for a
   column without one). options.stack adds the class 'table-stack' to the wrapper: at 760 px and
   below each row is then a block of labelled lines (the label from data-label), so a phone never
   scrolls the table sideways. */
export function scrollableTabStop(wrap) {
  if (typeof ResizeObserver !== 'function') return wrap;
  const sync = () => {
    if (!wrap.isConnected || !(wrap.clientWidth > 0)) return;
    if (wrap.scrollWidth > wrap.clientWidth) wrap.setAttribute('tabindex', '0');
    else if (document.activeElement !== wrap) wrap.removeAttribute('tabindex');
  };
  new ResizeObserver(sync).observe(wrap);
  return wrap;
}
export function table(columns, rows, label, options = {}) {
  const cellClass = (c) => [c.num ? 'num' : '', c.cls || ''].filter(Boolean).join(' ') || null;
  const head = el('tr', {}, columns.map((c) => el('th', { class: c.num ? 'num' : null, scope: 'col', text: c.label })));
  const body = rows.map((r) => el('tr', { class: r.onclick ? 'clickable' : null, onclick: r.onclick, tabindex: r.onclick ? 0 : null,
    onkeydown: r.onclick ? (e) => { if (e.key === 'Enter') r.onclick(); } : null },
    columns.map((c) => el('td', { class: cellClass(c), 'data-label': c.label == null ? '' : String(c.label) }, c.render(r.data)))));
  const name = label || `Table: ${columns.map((c) => c.label).filter(Boolean).join(', ')}`;
  const wrapClass = options && options.stack ? 'table-wrap table-stack' : 'table-wrap';
  return scrollableTabStop(el('div', { class: wrapClass, role: 'region', 'aria-label': name, tabindex: 0 },
    el('table', {}, el('thead', {}, head), el('tbody', {}, body))));
}
/* True when every row has the same value for key: the column carries no information. */
export const constant = (rows, key) => rows.length > 1 && rows.every((r) => r[key] === rows[0][key]);
export const focusIfVisible = (node) => { if (node.getBoundingClientRect().top < window.innerHeight) node.focus({ preventScroll: true }); };
