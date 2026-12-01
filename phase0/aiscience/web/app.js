/* AI for Science — single-page interface: this entry point plus the native ES modules under
   web/js/ (screens and shared helpers), loaded by index.html as <script type="module">. No build
   step, no external requests. All server text goes through textContent (never parsed as HTML),
   so nothing the API returns can inject markup.

   This file holds the screen table, the router (with the skip link and the unknown-page notice)
   and the boot sequence. Modules never import it: they reach it through document events
   ('app:refresh' with a screen key as detail re-fetches that screen; without one, the screen
   showing), and the API banner follows the 'api:unreachable' /
   'api:reachable' events that js/api.js raises. It also keeps the nav strip of the top bar
   (960 px and below, where the nav list scrolls sideways) in step: the current link is scrolled
   into view and data-overflow on the list names the edge(s) with more links ('start', 'end',
   'both'; absent when everything fits), which styles.css fades. */
import { $, el, focusIfVisible, showNotice } from './js/dom.js';
import { setUnreachable } from './js/api.js';
import { loadHealth } from './js/health.js';
import { renderAsk } from './js/ask.js';
import { renderHypothesize } from './js/hypothesize.js';
import { renderResearch } from './js/research.js';
import { renderLibrary } from './js/library.js';
import { renderKnowledge } from './js/knowledge.js';
import { renderAbout } from './js/about.js';

// ---------- router: each screen renders once and is toggled, so form state and polling survive navigation.
// The hash is '#name' or '#name/arg' (a leading '#/' is accepted). A render function may return the node to
// focus, or { focus, refresh, open }: refresh re-fetches its data sections every time the screen is shown;
// open(arg) receives the route argument ('' when there is none) every time the screen is routed to, before
// refresh; focus is the field focused when the page first loads on Ask (the only screen that does that).
// After a navigation focus goes to the screen's h1. ----------
const screens = { ask: renderAsk, hypothesize: renderHypothesize, research: renderResearch, library: renderLibrary, knowledge: renderKnowledge,
  about: renderAbout };
const titles = { ask: 'Ask', hypothesize: 'Hypothesize', research: 'Research', library: 'Library', knowledge: 'Knowledge',
  about: 'About' };
const mounted = new Map();   // route -> { node, refresh, open, focus }
let current = null;          // the screen showing, and the hash that showed it
let currentHash = '';
let dismissUnknown = null;   // clears the "Unknown page" notice
function refreshScreen(key) { const m = mounted.get(key); if (m && m.refresh) m.refresh(); }
function decode(s) { try { return decodeURIComponent(s); } catch { return s; } }
// Screen names are matched without regard to case; 'hypothesise' (British spelling) is Hypothesize.
const ALIASES = { hypothesise: 'hypothesize' };
function parseHash() {
  const raw = location.hash.replace(/^#\/?/, '');
  const i = raw.indexOf('/');
  const [name, arg] = i < 0 ? [decode(raw), ''] : [decode(raw.slice(0, i)), decode(raw.slice(i + 1))];
  const key = name.toLowerCase();
  return [Object.hasOwn(ALIASES, key) ? ALIASES[key] : key, arg, name];
}
const visibleHeading = () => document.querySelector('.screen:not([hidden]) h1');
function route() {
  const initial = current === null;
  const [name, arg, typed] = parseHash();
  if (name && !Object.hasOwn(screens, name)) {
    // Not a screen (a mistyped link, or a fragment such as #main): say so instead of showing Ask silently,
    // and put the address bar back to what is on screen.
    const key = current || 'ask';
    history.replaceState(null, '', current ? currentHash : '#ask');
    dismissUnknown = showNotice(`There is no page "#${typed}". Showing ${titles[key]} instead.`);
    if (current) return;   // the screen showing stays as it is, focus included
    return show('ask', '', true);
  }
  if (dismissUnknown) { dismissUnknown(); dismissUnknown = null; }
  // The address names the screen as the router knows it ('#About' becomes '#about').
  if (name && typed !== name) history.replaceState(null, '', '#' + name + location.hash.replace(/^#\/?[^/]*/, ''));
  show(name || 'ask', arg, initial);
}
// ---------- nav strip (top bar): overflow marks and the current link in view ----------
const strip = $('.nav-list');
const scrollable = () => Boolean(strip) && strip.scrollWidth > strip.clientWidth + 1;
function syncStrip() {
  if (!strip) return;
  if (!scrollable()) { delete strip.dataset.overflow; return; }
  const start = strip.scrollLeft > 1;
  const end = strip.scrollLeft + strip.clientWidth < strip.scrollWidth - 1;
  if (start && end) strip.dataset.overflow = 'both';
  else if (start || end) strip.dataset.overflow = start ? 'start' : 'end';
  else delete strip.dataset.overflow;
}
function currentLinkInView() {
  const a = strip && strip.querySelector('a[aria-current="page"]');
  if (a && scrollable()) a.scrollIntoView({ inline: 'nearest', block: 'nearest' });
  syncStrip();
}
if (strip) {
  strip.addEventListener('scroll', syncStrip, { passive: true });
  if (typeof ResizeObserver === 'function') new ResizeObserver(syncStrip).observe(strip);
}

function show(key, arg, initial) {
  current = key;
  currentHash = location.hash || '#ask';
  for (const a of document.querySelectorAll('.nav-list a[data-route]')) {
    if (a.dataset.route === key) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  }
  // styles.css widens #main for Knowledge. Not data-screen: that names the screen nodes inside #main.
  $('#main').dataset.view = key;
  document.title = `${titles[key]} · AI for Science`;
  if (!mounted.has(key)) {
    const node = el('div', { class: 'screen', 'data-screen': key });
    const ret = screens[key](node) || {};
    const spec = ret instanceof Node ? { focus: ret } : ret;
    mounted.set(key, { node, refresh: spec.refresh || null, open: spec.open || null, focus: spec.focus || null });
    $('#main').append(node);
  }
  for (const [k, m] of mounted) m.node.hidden = k !== key;
  const m = mounted.get(key);
  if (m.open) m.open(arg);
  else if (arg) { history.replaceState(null, '', '#' + key); currentHash = '#' + key; }   // the screen takes no argument
  refreshScreen(key);
  window.scrollTo(0, 0);
  currentLinkInView();
  if (!initial) { const h = visibleHeading(); if (h) h.focus({ preventScroll: true }); }
  else if (key === 'ask' && m.focus) focusIfVisible(m.focus);
}
// Skip link: focus the visible screen's heading (fallback #main) without touching the hash, which would
// otherwise read as a route.
$('a.skip').addEventListener('click', (e) => {
  e.preventDefault();
  (visibleHeading() || $('#main')).focus();
});
window.addEventListener('hashchange', route);
document.addEventListener('api:unreachable', () => setUnreachable(true));
document.addEventListener('api:reachable', () => setUnreachable(false));
document.addEventListener('app:refresh', (e) => refreshScreen(e.detail || current));
loadHealth();
route();
