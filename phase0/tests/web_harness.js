/* Node harness for the web UI modules (aiscience/web/js/*.js): no browser, no npm package.

   Usage: node tests/web_harness.js < case.json   (tests/webui.py builds the case and runs this)

   It installs a small DOM shim on globalThis (document, elements, text nodes, events, FormData,
   a fetch stub fed from the case, location/history, matchMedia, sessionStorage/localStorage,
   inert ResizeObserver/IntersectionObserver/MutationObserver that never call back, virtual
   timers), then import()s the module the case names, calls the named
   export with the case's arguments, runs the case's actions, and prints one JSON object on stdout.

   It never imports web/app.js: that module boots the router on load.

   Case fields (all optional except module and export):
     module      path under aiscience/web/, e.g. "js/ask.js" (a bare "ask.js" means "js/ask.js"),
                 or an inline "data:text/javascript,<code>" module (for tests of the harness itself)
     export      name of the export; a function is called with args, anything else is returned.
                 When the call returns a promise, the harness runs virtual timers (from one due timer
                 to the next) until it settles, for up to advance_ms or else 600000 virtual ms; a
                 promise still pending then fails the case with "export never settled (pending on a
                 virtual timer?)". So does a case still pending when the event loop empties.
     imports     extra modules imported first (same path rules)
     args        JSON values; three markers stand for things JSON cannot carry:
                   {"$el": "div"}    a fresh element, appended to document.body (a screen mount)
                   {"$set": [..]}    a Set of those values
                   {"$fn": "name"}   a function that records its calls under calls[name]
     fetch       {"<path>" | "<METHOD> <path>": response | [response, ...]}; a list is used in
                 order and its last item repeats. response = {"status": 200, "body": <json>} or
                 {"status": .., "text": "<raw body>"} or {"reject": "<message>"} (network error).
                 A path is matched with its query string first, then without. An unstubbed call
                 answers 404 {"detail": "harness: no fetch stub for ..."} and is recorded.
     page        [[tag, {attrs}], ...] elements appended to document.body before the import
                 (e.g. [["span", {"id": "status-chip"}]] for the header that health.js fills)
     url         initial location (default http://localhost:8080/)
     media       {"<media query>": true} answers for matchMedia (everything else is false)
     storage     {"session": {k: v}, "local": {k: v}} initial storage contents
     now         virtual clock start in ms since the epoch, default 2026-01-01T00:00:00Z
                 (Date.now() follows the virtual clock; new Date() without an argument does not)
     advance_ms  virtual milliseconds to run timers for, counted from the call (time spent waiting
                 for a returned promise is part of it), before the actions
     actions     [{"do": "click" | "submit" | "input" | "key" | "event" | "advance", ...}]
                   click/submit {"target": sel};  input {"target": sel, "value": v}
                   key {"target": sel, "key": "Enter", "shift"/"ctrl"/"meta"/"composing": bool}
                   event {"target": sel | "document" | "window", "type": t, "detail": d}
                   advance {"ms": n}
                 A target selector is looked up in the document, then in the returned node.

   Output: {"ok", "error" (when the call or an action threw), "value" (a returned non-node, as
   JSON), "text" (textContent of a returned node, or a returned primitive), "tree", "args"
   (trees of $el arguments), "body" (tree of document.body), "title", "active" (focused element),
   "fetches", "calls", "events" (CustomEvents that reached document or window, in order),
   "console" (console output and listener exceptions), "listener_errors" ([{type, name, message}]
   for each exception an event listener threw; the harness catches it like a browser does, so
   "ok" stays true and tests/webui.py fails the case instead), "rejections" (unhandled promise
   rejections, likewise), "storage", "now"}.
   A tree is {"tag", "attrs", "children"} with text nodes as strings; "value" (form controls) and
   "on" (event types with listeners) appear only when set. Selectors support tag, #id, .class,
   [attr], [attr op value], compound selectors, descendant and child combinators, and commas; any
   other syntax (pseudo-classes, sibling combinators, a doubled '>') throws so a missing feature
   is visible, not silently unmatched. There is no HTML parser: innerHTML, outerHTML and
   insertAdjacentHTML throw. There is no layout: sizes and getBoundingClientRect() are 0, and
   focus() follows the browser rules only for connected, visible, focusable (form control,
   a[href], summary or tabindex) elements. */
'use strict';

const path = require('node:path');
const { pathToFileURL } = require('node:url');

const WEB = path.resolve(__dirname, '..', 'aiscience', 'web');
const out = { ok: true, fetches: [], calls: {}, events: [], console: [], listener_errors: [], rejections: [] };

// ---------------------------------------------------------------- virtual timers and clock
const DEFAULT_NOW = Date.UTC(2026, 0, 1);   // a fixed start keeps output deterministic
let clock = 0;
let timerSeq = 0;
const timers = new Map();   // id -> { at, fn, args, every }
function addTimer(fn, ms, args, every) {
  const id = ++timerSeq;
  const delay = Math.max(0, Number(ms) || 0);
  timers.set(id, { at: clock + delay, fn, args, every: every ? Math.max(1, delay) : 0 });
  return id;
}
const nativeImmediate = setImmediate;
const tick = () => new Promise((r) => nativeImmediate(r));
async function settle() { for (let i = 0; i < 20; i++) await tick(); }
async function advance(ms) {
  const end = clock + Math.max(0, Number(ms) || 0);
  for (let runs = 0; runs < 100000; runs++) {
    let next = null;
    for (const [id, t] of timers) if (t.at <= end && (!next || t.at < next[1].at || (t.at === next[1].at && id < next[0]))) next = [id, t];
    if (!next) break;
    const [id, t] = next;
    clock = Math.max(clock, t.at);
    if (t.every) t.at = clock + t.every; else timers.delete(id);
    if (typeof t.fn === 'function') t.fn(...(t.args || []));
    await settle();
  }
  clock = end;
  await settle();
}

// ---------------------------------------------------------------- events
class Event {
  constructor(type, init = {}) {
    this.type = String(type);
    this.bubbles = !!init.bubbles;
    this.cancelable = !!init.cancelable;
    this.defaultPrevented = false;
    this.target = null;
    this.currentTarget = null;
    this._stop = false;
    this._stopNow = false;
  }
  preventDefault() { if (this.cancelable) this.defaultPrevented = true; }
  stopPropagation() { this._stop = true; }
  stopImmediatePropagation() { this._stop = true; this._stopNow = true; }
}
class CustomEvent extends Event {
  constructor(type, init = {}) { super(type, init); this.detail = init.detail === undefined ? null : init.detail; }
}
class KeyboardEvent extends Event {
  constructor(type, init = {}) {
    super(type, init);
    for (const k of ['key', 'code', 'shiftKey', 'ctrlKey', 'metaKey', 'altKey', 'isComposing', 'keyCode', 'repeat']) this[k] = init[k];
    this.shiftKey = !!this.shiftKey; this.ctrlKey = !!this.ctrlKey; this.metaKey = !!this.metaKey;
    this.altKey = !!this.altKey; this.isComposing = !!this.isComposing; this.keyCode = this.keyCode || 0;
  }
}
class MouseEvent extends Event {}
class InputEvent extends Event {}
class FocusEvent extends Event {}
class SubmitEvent extends Event {
  constructor(type, init = {}) { super(type, init); this.submitter = init.submitter || null; }
}

class Target {
  constructor() { this._listeners = new Map(); }
  addEventListener(type, fn, opts) {
    if (!fn) return;
    const list = this._listeners.get(type) || [];
    if (!list.some((l) => l.fn === fn)) list.push({ fn, once: !!(opts && typeof opts === 'object' && opts.once) });
    this._listeners.set(type, list);
  }
  removeEventListener(type, fn) {
    const list = this._listeners.get(type);
    if (list) this._listeners.set(type, list.filter((l) => l.fn !== fn));
  }
  _parentTarget() { return null; }
  _fire(ev) {
    ev.currentTarget = this;
    if (this === document || this === globalThis) ev._reached = ev._reached || (this === document ? 'document' : 'window');
    for (const l of [...(this._listeners.get(ev.type) || [])]) {
      if (l.once) this.removeEventListener(ev.type, l.fn);
      try {
        if (typeof l.fn === 'function') l.fn.call(this, ev); else l.fn.handleEvent(ev);
      } catch (err) {
        report('listener', err);
        out.listener_errors.push({ type: ev.type, name: err && err.name, message: String(err && err.message ? err.message : err) });
      }
      if (ev._stopNow) break;
    }
  }
  dispatchEvent(ev) {
    ev.target = this;
    for (let t = this; t; t = ev.bubbles ? t._parentTarget() : null) {
      t._fire(ev);
      if (ev._stop) break;
    }
    if (ev._reached && ev instanceof CustomEvent) {
      out.events.push({ type: ev.type, reached: ev._reached, detail: safeJson(ev.detail) });
    }
    ev.currentTarget = null;
    return !ev.defaultPrevented;
  }
}

// ---------------------------------------------------------------- nodes
const camelToData = (k) => 'data-' + k.replace(/[A-Z]/g, (c) => '-' + c.toLowerCase());
const dataToCamel = (a) => a.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
const BOOLEAN_ATTRS = ['hidden', 'disabled', 'required', 'readonly', 'multiple', 'open'];
const STRING_ATTRS = { id: 'id', title: 'title', name: 'name', type: 'type', href: 'href', src: 'src',
  placeholder: 'placeholder', role: 'role', rel: 'rel', target: 'target', htmlFor: 'for', lang: 'lang' };

class Node extends Target {
  constructor(nodeType) { super(); this.nodeType = nodeType; this.parentNode = null; this.childNodes = []; }
  get parentElement() { return this.parentNode instanceof Element ? this.parentNode : null; }
  get firstChild() { return this.childNodes[0] || null; }
  get lastChild() { return this.childNodes[this.childNodes.length - 1] || null; }
  get nextSibling() { const p = this.parentNode; return p ? p.childNodes[p.childNodes.indexOf(this) + 1] || null : null; }
  get previousSibling() { const p = this.parentNode; return p ? p.childNodes[p.childNodes.indexOf(this) - 1] || null : null; }
  get isConnected() { let n = this; while (n.parentNode) n = n.parentNode; return n === document; }
  get ownerDocument() { return document; }
  _parentTarget() { return this.parentNode || (this === document ? globalThis : null); }
  get textContent() { return this.childNodes.map((c) => c.textContent).join(''); }
  set textContent(v) {
    this._detachAll();
    const s = v == null ? '' : String(v);
    if (s) this._insert(new Text(s), null);
  }
  _detachAll() { for (const c of this.childNodes) c.parentNode = null; this.childNodes = []; }
  _adopt(child) {
    if (child == null) throw new TypeError('harness: cannot insert ' + child);
    if (!(child instanceof Node)) return [new Text(String(child))];
    if (child instanceof DocumentFragment) { const kids = [...child.childNodes]; child._detachAll(); return kids; }
    for (let a = this; a; a = a.parentNode) if (a === child) throw new Error('HierarchyRequestError: a node cannot contain itself');
    if (child.parentNode) child.parentNode._removeChild(child);
    return [child];
  }
  _removeChild(child) {
    const i = this.childNodes.indexOf(child);
    if (i >= 0) { this.childNodes.splice(i, 1); child.parentNode = null; }
    if (document && document.activeElement && !document.activeElement.isConnected) document.activeElement = null;
  }
  _insert(child, before) {
    const kids = this._adopt(child);
    let i = before ? this.childNodes.indexOf(before) : -1;
    if (i < 0) i = this.childNodes.length;
    for (const k of kids) { k.parentNode = this; this.childNodes.splice(i++, 0, k); }
    return child;
  }
  appendChild(c) { return this._insert(c, null); }
  insertBefore(c, ref) { return this._insert(c, ref); }
  removeChild(c) { this._removeChild(c); return c; }
  replaceChild(n, old) { this._insert(n, old); this._removeChild(old); return old; }
  append(...nodes) { for (const n of nodes) this._insert(n, null); }
  prepend(...nodes) { const first = this.firstChild; for (const n of nodes) this._insert(n, first); }
  replaceChildren(...nodes) {
    for (const c of [...this.childNodes]) this._removeChild(c);
    for (const n of nodes) this._insert(n, null);
  }
  remove() { if (this.parentNode) this.parentNode._removeChild(this); }
  before(...nodes) { if (this.parentNode) for (const n of nodes) this.parentNode._insert(n, this); }
  after(...nodes) { const p = this.parentNode; if (!p) return; const ref = this.nextSibling; for (const n of nodes) p._insert(n, ref); }
  replaceWith(...nodes) { const p = this.parentNode; if (!p) return; const ref = this.nextSibling; p._removeChild(this); for (const n of nodes) p._insert(n, ref); }
  contains(n) { for (; n; n = n.parentNode) if (n === this) return true; return false; }
  hasChildNodes() { return this.childNodes.length > 0; }
  get children() { return this.childNodes.filter((c) => c instanceof Element); }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { const c = this.children; return c[c.length - 1] || null; }
  get childElementCount() { return this.children.length; }
  *_descendants() { for (const c of this.childNodes) if (c instanceof Element) { yield c; yield* c._descendants(); } }
  querySelectorAll(sel) { const m = compile(sel); return [...this._descendants()].filter((e) => m(e)); }
  querySelector(sel) { const m = compile(sel); for (const e of this._descendants()) if (m(e)) return e; return null; }
  getElementById(id) { for (const e of this._descendants()) if (e.getAttribute('id') === id) return e; return null; }
}
class Text extends Node {
  constructor(data) { super(3); this.data = String(data); }
  get textContent() { return this.data; }
  set textContent(v) { this.data = v == null ? '' : String(v); }
  get nodeValue() { return this.data; }
}
class DocumentFragment extends Node { constructor() { super(11); } }

function makeStyle() {
  const props = new Map();
  const kebab = (k) => k.replace(/[A-Z]/g, (c) => '-' + c.toLowerCase());
  const api = {
    setProperty(k, v) { if (v == null || v === '') props.delete(k); else props.set(k, String(v)); },
    getPropertyValue(k) { return props.get(k) || ''; },
    removeProperty(k) { const v = props.get(k) || ''; props.delete(k); return v; },
  };
  return new Proxy(api, {
    get(t, k) {
      if (k in t) return t[k];
      if (k === 'cssText') return [...props].map(([a, b]) => `${a}: ${b};`).join(' ');
      if (typeof k === 'string') return props.get(kebab(k)) || '';
      return undefined;
    },
    set(t, k, v) {
      if (k === 'cssText') {
        props.clear();
        for (const decl of String(v || '').split(';')) {
          const i = decl.indexOf(':');
          if (i > 0) props.set(decl.slice(0, i).trim().toLowerCase(), decl.slice(i + 1).trim());
        }
      } else if (typeof k === 'string') api.setProperty(kebab(k), v);
      return true;
    },
  });
}

class ClassList {
  constructor(el) { this._el = el; }
  _get() { return (this._el.getAttribute('class') || '').split(/\s+/).filter(Boolean); }
  _set(list) { this._el.setAttribute('class', [...new Set(list)].join(' ')); }
  add(...c) { this._set([...this._get(), ...c]); }
  remove(...c) { this._set(this._get().filter((x) => !c.includes(x))); }
  contains(c) { return this._get().includes(c); }
  toggle(c, force) { const on = force === undefined ? !this.contains(c) : !!force; if (on) this.add(c); else this.remove(c); return on; }
  replace(a, b) { if (!this.contains(a)) return false; this._set(this._get().map((x) => (x === a ? b : x))); return true; }
  item(i) { return this._get()[i] || null; }
  get length() { return this._get().length; }
  get value() { return this._get().join(' '); }
  [Symbol.iterator]() { return this._get()[Symbol.iterator](); }
  toString() { return this.value; }
}

const noMarkup = (api) => new Error(`harness: ${api} is not supported; use textContent / el()`);
const FOCUSABLE = new Set(['a', 'button', 'input', 'select', 'textarea', 'summary']);
const FORM_CONTROLS = new Set(['input', 'select', 'textarea', 'button']);

class Element extends Node {
  constructor(tag) {
    super(1);
    this.localName = String(tag).toLowerCase();
    this._attrs = new Map();
    this.style = makeStyle();
    this.classList = new ClassList(this);
    this._value = null;
    this._checked = null;
    this._selected = null;
    this.clientWidth = 0;
    this.clientHeight = 0;
    const el = this;
    this.dataset = new Proxy({}, {
      get: (_, k) => (typeof k === 'string' && el.hasAttribute(camelToData(k)) ? el.getAttribute(camelToData(k)) : undefined),
      set: (_, k, v) => { el.setAttribute(camelToData(k), v); return true; },
      deleteProperty: (_, k) => { el.removeAttribute(camelToData(k)); return true; },
      has: (_, k) => el.hasAttribute(camelToData(k)),
      ownKeys: () => [...el._attrs.keys()].filter((a) => a.startsWith('data-')).map(dataToCamel),
      getOwnPropertyDescriptor: (_, k) => (el.hasAttribute(camelToData(k))
        ? { enumerable: true, configurable: true, value: el.getAttribute(camelToData(k)) } : undefined),
    });
  }
  get tagName() { return this.localName.toUpperCase(); }
  get nodeName() { return this.tagName; }
  getAttribute(k) { k = String(k).toLowerCase(); return k === 'style' ? (this.style.cssText || null) : (this._attrs.has(k) ? this._attrs.get(k) : null); }
  setAttribute(k, v) { k = String(k).toLowerCase(); if (k === 'style') this.style.cssText = String(v); else this._attrs.set(k, String(v)); }
  removeAttribute(k) { k = String(k).toLowerCase(); if (k === 'style') this.style.cssText = ''; else this._attrs.delete(k); }
  hasAttribute(k) { return this.getAttribute(k) !== null; }
  toggleAttribute(k, force) { const on = force === undefined ? !this.hasAttribute(k) : !!force; if (on) this.setAttribute(k, ''); else this.removeAttribute(k); return on; }
  get attributes() { return [...this._attrs].map(([name, value]) => ({ name, value })); }
  get className() { return this.getAttribute('class') || ''; }
  set className(v) { this.setAttribute('class', v == null ? '' : v); }
  get tabIndex() { const t = this.getAttribute('tabindex'); return t === null ? (this._focusableByDefault() ? 0 : -1) : Number(t); }
  set tabIndex(v) { this.setAttribute('tabindex', v); }
  _focusableByDefault() { return FOCUSABLE.has(this.localName) && (this.localName !== 'a' || this.hasAttribute('href')); }
  get value() {
    if (this.localName === 'select') { const o = this._selectedOption(); return o ? o.value : ''; }
    if (this.localName === 'option') return this._value != null ? this._value : (this.hasAttribute('value') ? this.getAttribute('value') : this.textContent);
    if (this._value != null) return this._value;
    if (this.localName === 'textarea') return this.textContent;
    return this.getAttribute('value') || '';
  }
  set value(v) {
    if (this.localName === 'select') { for (const o of this.querySelectorAll('option')) o._selected = o.value === String(v); return; }
    this._value = v == null ? '' : String(v);
  }
  get checked() { return this._checked != null ? this._checked : this.hasAttribute('checked'); }
  set checked(v) { this._checked = !!v; }
  get selected() { return this._selected != null ? this._selected : this.hasAttribute('selected'); }
  set selected(v) { this._selected = !!v; }
  _selectedOption() { const opts = this.querySelectorAll('option'); return opts.find((o) => o.selected) || opts[0] || null; }
  get options() { return this.querySelectorAll('option'); }
  get form() { let n = this.parentNode; while (n && !(n instanceof Element && n.localName === 'form')) n = n.parentNode; return n || null; }
  get elements() { return [...this._descendants()].filter((e) => FORM_CONTROLS.has(e.localName)); }
  get open() { return this.hasAttribute('open'); }
  set open(v) { this.toggleAttribute('open', !!v); }
  matches(sel) { return compile(sel)(this); }
  closest(sel) { const m = compile(sel); for (let n = this; n instanceof Element; n = n.parentNode) if (m(n)) return n; return null; }
  getElementsByTagName(t) { t = t.toLowerCase(); return [...this._descendants()].filter((e) => t === '*' || e.localName === t); }
  getElementsByClassName(c) { return [...this._descendants()].filter((e) => e.classList.contains(c)); }
  focus() {
    if (!this.isConnected || this.disabled) return;
    for (let a = this; a instanceof Element; a = a.parentNode) if (a.hidden) return;   // hidden = display: none
    if (!this.hasAttribute('tabindex') && !this._focusableByDefault()) return;
    const prev = document.activeElement;
    if (prev === this) return;
    document.activeElement = this;
    if (prev) prev.dispatchEvent(new FocusEvent('blur'));
    this.dispatchEvent(new FocusEvent('focus'));
  }
  blur() { if (document.activeElement === this) { document.activeElement = null; this.dispatchEvent(new FocusEvent('blur')); } }
  click() {
    if (this.disabled) return;
    const ev = new MouseEvent('click', { bubbles: true, cancelable: true });
    this.dispatchEvent(ev);
    if (ev.defaultPrevented) return;
    const type = (this.getAttribute('type') || (this.localName === 'button' ? 'submit' : '')).toLowerCase();
    if (this.localName === 'input' && (type === 'checkbox' || type === 'radio')) { this.checked = type === 'radio' ? true : !this.checked; this.dispatchEvent(new Event('change', { bubbles: true })); }
    if ((this.localName === 'button' || this.localName === 'input') && type === 'submit' && this.form) this.form.requestSubmit(this);
    if (this.localName === 'summary' && this.parentNode && this.parentNode.localName === 'details') this.parentNode.open = !this.parentNode.open;
  }
  requestSubmit(submitter) {
    const ev = new SubmitEvent('submit', { bubbles: true, cancelable: true, submitter: submitter || null });
    this.dispatchEvent(ev);
  }
  submit() {}
  reset() { for (const e of this.elements) { e._value = null; e._checked = null; } }
  scrollIntoView() {}
  scrollTo() {}
  /* No HTML parser: markup APIs throw so a module that uses them fails loudly instead of storing a
     plain property that renders nothing. */
  get innerHTML() { throw noMarkup('innerHTML'); }
  set innerHTML(_v) { throw noMarkup('innerHTML'); }
  get outerHTML() { throw noMarkup('outerHTML'); }
  set outerHTML(_v) { throw noMarkup('outerHTML'); }
  insertAdjacentHTML() { throw noMarkup('insertAdjacentHTML'); }
  getBoundingClientRect() { return { top: 0, left: 0, right: 0, bottom: 0, width: 0, height: 0, x: 0, y: 0 }; }
  getClientRects() { return []; }
  cloneNode(deep) {
    const c = document.createElement(this.localName);
    for (const [k, v] of this._attrs) c._attrs.set(k, v);
    c.style.cssText = this.style.cssText;
    if (deep) for (const k of this.childNodes) c.append(k instanceof Text ? new Text(k.data) : k.cloneNode(true));
    return c;
  }
}
for (const name of BOOLEAN_ATTRS) {
  Object.defineProperty(Element.prototype, name === 'readonly' ? 'readOnly' : name, {
    get() { return this.hasAttribute(name); },
    set(v) { this.toggleAttribute(name, !!v); },
    configurable: true,
  });
}
for (const [prop, attr] of Object.entries(STRING_ATTRS)) {
  Object.defineProperty(Element.prototype, prop, {
    get() { return this.getAttribute(attr) || ''; },
    set(v) { this.setAttribute(attr, v); },
    configurable: true,
  });
}

class Document extends Node {
  constructor() {
    super(9);
    this.activeElement = null;
    this.title = '';
    this.documentElement = new Element('html');
    this.head = new Element('head');
    this.body = new Element('body');
    this.documentElement.append(this.head, this.body);
    this.childNodes = [this.documentElement];
    this.documentElement.parentNode = this;
    this.readyState = 'complete';
    this.visibilityState = 'visible';
    this.hidden = false;
  }
  createElement(tag) { return new Element(tag); }
  createElementNS(_ns, tag) { return new Element(tag); }
  createTextNode(s) { return new Text(s); }
  createDocumentFragment() { return new DocumentFragment(); }
  hasFocus() { return true; }
}

// ---------------------------------------------------------------- selectors
const ID = '[-\\w\\u00a0-\\uffff]+';
function parseCompound(src) {
  const re = new RegExp(`^(\\*|${ID})?((?:#${ID}|\\.${ID}|\\[\\s*[-\\w:]+\\s*(?:[~|^$*]?=\\s*(?:"[^"]*"|'[^']*'|[^\\]\\s]+)\\s*)?\\])*)$`, 'u');
  const m = re.exec(src);
  if (!m) throw new SyntaxError(`harness: selector part ${JSON.stringify(src)} is not supported`);
  const tag = m[1] && m[1] !== '*' ? m[1].toLowerCase() : null;
  const tests = [];
  if (tag) tests.push((e) => e.localName === tag);
  const partRe = new RegExp(`#(${ID})|\\.(${ID})|\\[\\s*([-\\w:]+)\\s*(?:([~|^$*]?=)\\s*("[^"]*"|'[^']*'|[^\\]\\s]+)\\s*)?\\]`, 'gu');
  let p;
  while ((p = partRe.exec(m[2]))) {
    if (p[1]) { const id = p[1]; tests.push((e) => e.getAttribute('id') === id); }
    else if (p[2]) { const c = p[2]; tests.push((e) => e.classList.contains(c)); }
    else {
      const name = p[3];
      const op = p[4];
      const want = p[5] == null ? null : p[5].replace(/^(["'])(.*)\1$/, '$2');
      tests.push((e) => {
        const v = e.getAttribute(name);
        if (v === null) return false;
        if (!op) return true;
        if (op === '=') return v === want;
        if (op === '~=') return v.split(/\s+/).includes(want);
        if (op === '^=') return v.startsWith(want);
        if (op === '$=') return v.endsWith(want);
        if (op === '*=') return v.includes(want);
        return v === want || v.startsWith(want + '-');
      });
    }
  }
  return (e) => tests.every((t) => t(e));
}
/* Splits on `sep` (a regex for one character) outside brackets and quotes. */
function splitTop(src, sep) {
  const parts = [];
  let cur = '', depth = 0, quote = null;
  for (const ch of src) {
    if (quote) { if (ch === quote) quote = null; cur += ch; continue; }
    if (ch === '"' || ch === "'") quote = ch;
    else if (ch === '[') depth++;
    else if (ch === ']') depth--;
    if (depth === 0 && sep.test(ch)) { parts.push(cur); cur = ''; if (ch === '>') parts.push('>'); continue; }
    cur += ch;
  }
  parts.push(cur);
  return parts;
}
function compileComplex(src) {
  const tokens = splitTop(src.trim(), /[\s>]/).map((t) => t.trim()).filter(Boolean);
  const doubled = tokens.some((t, i) => t === '>' && tokens[i + 1] === '>');   // 'a >> b', 'a > > b'
  if (!tokens.length || doubled || tokens[0] === '>' || tokens[tokens.length - 1] === '>') throw new SyntaxError(`harness: selector ${JSON.stringify(src)} is not supported`);
  const steps = [];   // [{ test, comb }] right to left; comb links this step to the one on its left
  for (let i = tokens.length - 1; i >= 0; i--) {
    if (tokens[i] === '>') continue;
    const comb = i > 0 && tokens[i - 1] === '>' ? '>' : ' ';
    steps.push({ test: parseCompound(tokens[i]), comb });
  }
  const match = (e, k) => {
    if (!steps[k].test(e)) return false;
    if (k === steps.length - 1) return true;
    if (steps[k].comb === '>') return e.parentNode instanceof Element && match(e.parentNode, k + 1);
    for (let a = e.parentNode; a instanceof Element; a = a.parentNode) if (match(a, k + 1)) return true;
    return false;
  };
  return (e) => match(e, 0);
}
function compile(sel) {
  const groups = splitTop(String(sel), /,/).map(compileComplex);
  return (e) => e instanceof Element && groups.some((g) => g(e));
}

// ---------------------------------------------------------------- FormData, Storage, fetch
class FormData {
  constructor(form) {
    this._pairs = [];
    if (!form) return;
    for (const e of form.elements) {
      const name = e.getAttribute('name');
      if (!name || e.disabled || e.localName === 'button') continue;
      const type = (e.getAttribute('type') || '').toLowerCase();
      if ((type === 'checkbox' || type === 'radio') && !e.checked) continue;
      if (type === 'submit' || type === 'button' || type === 'reset') continue;
      this._pairs.push([name, (type === 'checkbox' || type === 'radio') && !e.hasAttribute('value') ? 'on' : e.value]);
    }
  }
  get(k) { const p = this._pairs.find(([n]) => n === k); return p ? p[1] : null; }
  getAll(k) { return this._pairs.filter(([n]) => n === k).map(([, v]) => v); }
  has(k) { return this._pairs.some(([n]) => n === k); }
  set(k, v) { this.delete(k); this._pairs.push([k, String(v)]); }
  append(k, v) { this._pairs.push([k, String(v)]); }
  delete(k) { this._pairs = this._pairs.filter(([n]) => n !== k); }
  entries() { return this._pairs[Symbol.iterator](); }
  keys() { return this._pairs.map(([k]) => k)[Symbol.iterator](); }
  values() { return this._pairs.map(([, v]) => v)[Symbol.iterator](); }
  [Symbol.iterator]() { return this.entries(); }
}
class Storage {
  constructor(init) { this._m = new Map(Object.entries(init || {}).map(([k, v]) => [k, String(v)])); }
  get length() { return this._m.size; }
  key(i) { return [...this._m.keys()][i] ?? null; }
  getItem(k) { return this._m.has(String(k)) ? this._m.get(String(k)) : null; }
  setItem(k, v) { this._m.set(String(k), String(v)); }
  removeItem(k) { this._m.delete(String(k)); }
  clear() { this._m.clear(); }
  _dump() { return Object.fromEntries(this._m); }
}
class Response {
  constructor(spec) {
    this.status = spec.status == null ? 200 : Number(spec.status);
    this.statusText = spec.statusText || '';
    this.ok = this.status >= 200 && this.status < 300;
    this._text = spec.text != null ? String(spec.text) : (spec.body === undefined ? '' : JSON.stringify(spec.body));
    const headers = Object.fromEntries(Object.entries(spec.headers || {}).map(([k, v]) => [k.toLowerCase(), String(v)]));
    if (!('content-type' in headers)) headers['content-type'] = spec.text != null ? 'text/plain' : 'application/json';
    this.headers = { get: (k) => headers[String(k).toLowerCase()] ?? null, has: (k) => String(k).toLowerCase() in headers };
  }
  async text() { return this._text; }
  async json() { return JSON.parse(this._text); }
  clone() { return Object.assign(Object.create(Response.prototype), this); }
}
function makeFetch(table) {
  const used = new Map();
  return async function fetch(input, init = {}) {
    const url = new URL(typeof input === 'string' || input instanceof URL ? String(input) : input.url, location.href);
    const method = String(init.method || 'GET').toUpperCase();
    const full = url.pathname + url.search;
    let body = init.body;
    if (typeof body === 'string') { try { body = JSON.parse(body); } catch { /* keep the string */ } }
    const keys = [`${method} ${full}`, full, `${method} ${url.pathname}`, url.pathname];
    const key = keys.find((k) => Object.prototype.hasOwnProperty.call(table, k));
    out.fetches.push({ method, path: full, body: body === undefined ? null : safeJson(body), matched: key || null });
    if (!key) return new Response({ status: 404, body: { detail: `harness: no fetch stub for ${method} ${full}` } });
    let spec = table[key];
    if (Array.isArray(spec)) {
      const n = used.get(key) || 0;
      used.set(key, n + 1);
      spec = spec[Math.min(n, spec.length - 1)];
    }
    if (spec && spec.reject != null) throw new TypeError(String(spec.reject));
    return new Response(spec || {});
  };
}

// ---------------------------------------------------------------- location, history, window
function makeLocation(start) {
  let url = new URL(start);
  const loc = {
    get href() { return url.href; },
    set href(v) { setUrl(new URL(String(v), url.href), true); },
    get hash() { return url.hash; },
    set hash(v) { const u = new URL(url.href); u.hash = String(v); setUrl(u, true); },
    get pathname() { return url.pathname; },
    get search() { return url.search; },
    get origin() { return url.origin; },
    get host() { return url.host; },
    get hostname() { return url.hostname; },
    get protocol() { return url.protocol; },
    get port() { return url.port; },
    assign(v) { this.href = v; },
    replace(v) { this.href = v; },
    reload() {},
    toString() { return url.href; },
  };
  function setUrl(next, fireHash) {
    const prev = url;
    url = next;
    if (fireHash && prev.hash !== next.hash && prev.href.split('#')[0] === next.href.split('#')[0]) {
      queueMicrotask(() => globalThis.dispatchEvent(new Event('hashchange')));
    }
  }
  loc._set = setUrl;
  return loc;
}

function install(c) {
  const g = globalThis;
  const win = new Target();
  // globalThis itself becomes the window: copy the listener store and methods onto it.
  g._listeners = win._listeners;
  for (const k of ['addEventListener', 'removeEventListener', 'dispatchEvent', '_fire', '_parentTarget']) g[k] = Target.prototype[k];
  Object.assign(g, { Event, CustomEvent, KeyboardEvent, MouseEvent, InputEvent, FocusEvent, SubmitEvent,
    EventTarget: Target, Node, Text, Element, HTMLElement: Element, DocumentFragment, Document, FormData, Response });
  g.window = g;
  g.self = g;
  g.document = new Document();
  g.location = makeLocation(c.url || 'http://localhost:8080/');
  const stack = [];
  g.history = {
    get length() { return stack.length + 1; },
    state: null,
    pushState(state, _t, u) { this.state = state; stack.push(location.href); if (u != null) location._set(new URL(String(u), location.href), false); },
    replaceState(state, _t, u) { this.state = state; if (u != null) location._set(new URL(String(u), location.href), false); },
    back() {}, forward() {}, go() {},
  };
  const media = c.media || {};
  g.matchMedia = (q) => ({ matches: !!media[q], media: q, onchange: null,
    addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
  const storage = c.storage || {};
  g.sessionStorage = new Storage(storage.session);
  g.localStorage = new Storage(storage.local);
  g.fetch = makeFetch(c.fetch || {});
  g.innerWidth = 1280;
  g.innerHeight = 800;
  g.scrollX = 0;
  g.scrollY = 0;
  g.scrollTo = () => {};
  g.scroll = () => {};
  g.getComputedStyle = (e) => e.style;
  g.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
  g.IntersectionObserver = class { observe() {} unobserve() {} disconnect() {} takeRecords() { return []; } };
  g.MutationObserver = class { observe() {} disconnect() {} takeRecords() { return []; } };
  clock = c.now != null ? Number(c.now) : DEFAULT_NOW;
  Date.now = () => clock;
  g.setTimeout = (fn, ms, ...a) => addTimer(fn, ms, a, false);
  g.setInterval = (fn, ms, ...a) => addTimer(fn, ms, a, true);
  g.clearTimeout = (id) => { timers.delete(id); };
  g.clearInterval = g.clearTimeout;
  g.requestAnimationFrame = (fn) => addTimer(() => fn(clock), 16, [], false);
  g.cancelAnimationFrame = g.clearTimeout;
  for (const [tag, attrs] of c.page || []) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === 'text') e.textContent = v; else e.setAttribute(k, v === true ? '' : String(v));
    }
    document.body.append(e);
  }
}

// ---------------------------------------------------------------- serialisation
function tree(n) {
  if (n instanceof Text) return n.data;
  if (!(n instanceof Node)) return null;
  if (!(n instanceof Element)) return { tag: '#' + (n instanceof DocumentFragment ? 'fragment' : 'document'), attrs: {}, children: n.childNodes.map(tree) };
  const attrs = {};
  for (const [k, v] of n._attrs) attrs[k] = v;
  if (n.style.cssText) attrs.style = n.style.cssText;
  const t = { tag: n.localName, attrs, children: n.childNodes.map(tree) };
  if (['input', 'textarea', 'select'].includes(n.localName) && n.value !== '') t.value = n.value;
  if (n.localName === 'input' && n._checked != null) t.checked = n._checked;
  const on = [...n._listeners].filter(([, l]) => l.length).map(([k]) => k);
  if (on.length) t.on = on;
  return t;
}
function safeJson(v, depth = 0) {
  if (v instanceof Node) return tree(v);
  if (v === undefined) return null;
  if (typeof v === 'function') return '[function]';
  if (typeof v === 'number' && !Number.isFinite(v)) return String(v);
  if (v === null || typeof v !== 'object') return v;
  if (depth > 20) return '[deep]';
  if (v instanceof Set) return [...v].map((x) => safeJson(x, depth + 1));
  if (v instanceof Map) return Object.fromEntries([...v].map(([k, x]) => [String(k), safeJson(x, depth + 1)]));
  if (v instanceof Error) return { name: v.name, message: v.message, status: v.status ?? null };
  if (Array.isArray(v)) return v.map((x) => safeJson(x, depth + 1));
  return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, safeJson(x, depth + 1)]));
}
function describe(e) {
  if (!(e instanceof Element)) return null;
  return { tag: e.localName, id: e.getAttribute('id'), class: e.getAttribute('class'), text: e.textContent.slice(0, 200) };
}
function report(where, err) {
  out.console.push({ level: 'error', text: `${where}: ${err && err.stack ? err.stack : err}` });
}

// ---------------------------------------------------------------- case runner
function resolveModule(spec) {
  if (String(spec).startsWith('data:text/javascript,')) return String(spec);   // inline test module
  const rel = String(spec).includes('/') || spec === 'app.js' ? String(spec) : 'js/' + spec;
  const file = path.resolve(WEB, rel);
  if (!file.startsWith(WEB + path.sep)) throw new Error(`harness: module ${spec} is outside aiscience/web`);
  if (file === path.join(WEB, 'app.js')) throw new Error('harness: web/app.js boots the router on import and is never loaded here');
  return pathToFileURL(file).href;
}
function decodeArg(a, mounts) {
  if (Array.isArray(a)) return a.map((x) => decodeArg(x, mounts));
  if (a && typeof a === 'object') {
    const keys = Object.keys(a);
    if (keys.length === 1 && keys[0] === '$el') {
      const e = document.createElement(a.$el || 'div');
      document.body.append(e);
      mounts.push(e);
      return e;
    }
    if (keys.length === 1 && keys[0] === '$set') return new Set(decodeArg(a.$set, mounts));
    if (keys.length === 1 && keys[0] === '$fn') {
      const name = String(a.$fn);
      out.calls[name] = out.calls[name] || [];
      return (...args) => { out.calls[name].push(safeJson(args)); };
    }
    return Object.fromEntries(keys.map((k) => [k, decodeArg(a[k], mounts)]));
  }
  return a;
}
function findTarget(sel, result) {
  if (sel === 'document') return document;
  if (sel === 'window') return globalThis;
  const hit = document.querySelector(sel)
    || (result instanceof Element && !result.isConnected && (result.matches(sel) ? result : result.querySelector(sel)));
  if (!hit) throw new Error(`harness: no element matches ${JSON.stringify(sel)}`);
  return hit;
}
async function runAction(a, result) {
  const kind = a.do;
  if (kind === 'advance') return advance(a.ms);
  const t = findTarget(a.target, result);
  if (kind === 'click') t.click();
  else if (kind === 'submit') (t.localName === 'form' ? t : t.form).requestSubmit();
  else if (kind === 'input') {
    t.value = a.value;
    t.dispatchEvent(new InputEvent('input', { bubbles: true }));
    t.dispatchEvent(new Event('change', { bubbles: true }));
  } else if (kind === 'key') {
    const init = { key: a.key, bubbles: true, cancelable: true, shiftKey: a.shift, ctrlKey: a.ctrl, metaKey: a.meta, altKey: a.alt, isComposing: a.composing, keyCode: a.keyCode };
    t.dispatchEvent(new KeyboardEvent('keydown', init));
    t.dispatchEvent(new KeyboardEvent('keyup', init));
  } else if (kind === 'event') t.dispatchEvent(new CustomEvent(a.type, { bubbles: !!a.bubbles, cancelable: true, detail: a.detail }));
  else throw new Error(`harness: unknown action ${JSON.stringify(kind)}`);
  await settle();
  return undefined;
}

/* Awaits `p` while running virtual timers: an export that awaits setTimeout would otherwise never
   settle, because nothing else moves the virtual clock. It jumps from one due timer to the next,
   up to `cap` virtual ms, and throws when `p` is still pending after that (or no timer is left). */
const NEVER_SETTLED = 'export never settled (pending on a virtual timer?)';
const WAIT_CAP_MS = 600000;
async function awaitWithTimers(p, cap) {
  let state = 'pending', value, error;
  p.then((v) => { state = 'ok'; value = v; }, (e) => { state = 'err'; error = e; });
  const start = clock;
  await settle();
  while (state === 'pending') {
    let next = Infinity;
    for (const t of timers.values()) next = Math.min(next, t.at);
    if (next === Infinity || next - start > cap) break;
    await advance(next - clock);
  }
  if (state === 'pending') throw new Error(`harness: ${NEVER_SETTLED}; waited ${clock - start} virtual ms`);
  if (state === 'err') throw error;
  return value;
}

let finished = false;
function finish(result, mounts) {
  if (finished) return;
  finished = true;
  try {
    out.value = result instanceof Node ? null : safeJson(result);
    out.text = result instanceof Node ? result.textContent : (result == null ? null : (typeof result === 'object' ? null : String(result)));
    out.tree = result instanceof Node ? tree(result) : null;
    out.args = mounts.map(tree);
    out.body = typeof document === 'undefined' ? null : tree(document.body);
    out.title = typeof document === 'undefined' ? '' : document.title;
    out.active = typeof document === 'undefined' ? null : describe(document.activeElement);
    out.storage = typeof sessionStorage === 'undefined' ? null : { session: sessionStorage._dump(), local: localStorage._dump() };
    out.now = clock;
  } catch (err) {
    out.ok = false;
    out.error = out.error || { name: 'HarnessError', message: 'could not serialise the result: ' + err.message, stack: String(err.stack || '') };
  }
  let text;
  try { text = JSON.stringify(out); } catch (err) { text = JSON.stringify({ ok: false, error: { name: 'HarnessError', message: 'output is not serialisable: ' + err.message } }); }
  process.stdout.write(text + '\n', () => process.exit(0));
}

const run = { result: undefined, mounts: [] };
async function main() {
  let raw = '';
  for await (const chunk of process.stdin) raw += chunk;
  const c = JSON.parse(raw || '{}');
  if (!c.module || !c.export) throw new Error('harness: a case needs "module" and "export"');
  for (const level of ['log', 'info', 'warn', 'error', 'debug']) {
    console[level] = (...a) => out.console.push({ level, text: a.map((x) => (typeof x === 'string' ? x : JSON.stringify(safeJson(x)))).join(' ') });
  }
  process.on('unhandledRejection', (err) => out.rejections.push(String(err && err.message ? err.message : err)));
  install(c);
  try {
    for (const m of c.imports || []) await import(resolveModule(m));
    const mod = await import(resolveModule(c.module));
    if (!(c.export in mod)) throw new Error(`harness: ${c.module} has no export ${JSON.stringify(c.export)} (exports: ${Object.keys(mod).join(', ')})`);
    const exp = mod[c.export];
    run.result = typeof exp === 'function' ? exp(...decodeArg(c.args || [], run.mounts)) : exp;
    const t0 = clock;
    if (run.result && typeof run.result.then === 'function') {
      run.result = await awaitWithTimers(run.result, c.advance_ms ? Number(c.advance_ms) : WAIT_CAP_MS);
    }
    await settle();
    // advance_ms counts from the call, so time spent waiting for the export is part of it.
    if (c.advance_ms && clock - t0 < c.advance_ms) await advance(c.advance_ms - (clock - t0));
    for (const a of c.actions || []) await runAction(a, run.result);
  } catch (err) {
    out.ok = false;
    out.error = { name: err && err.name, message: String(err && err.message ? err.message : err), stack: err && err.stack ? String(err.stack) : '' };
  }
}

// The event loop empties while main() is still awaiting (an import or action pending on a virtual
// timer, say): report that instead of exiting with no output.
process.on('beforeExit', () => {
  if (finished) return;
  out.ok = false;
  out.error = { name: 'HarnessError', message: `harness: ${NEVER_SETTLED}; the case was still pending when the event loop emptied`, stack: '' };
  finish(run.result, run.mounts);
});
main().catch((err) => { out.ok = false; out.error = { name: 'HarnessError', message: String(err && err.message ? err.message : err), stack: String(err && err.stack || '') }; })
  .finally(() => finish(run.result, run.mounts));
