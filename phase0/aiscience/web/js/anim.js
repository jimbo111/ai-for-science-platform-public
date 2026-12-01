// ---------- Lottie animations: lazy player, cached animation files, reduced motion ----------
// mountAnim(host, slug, opts) fills an aria-hidden host span (class "lx lx-20|24|48|96") with one of
// the animations in /static/anim/. It returns a handle at once; nothing is awaited by the caller.
//
// The player (vendor/lottie_light.min.js: lottie-web 5.13.0, light build, SVG renderer only, no
// expressions) is loaded on first use by appending one same-origin classic <script>, which defines
// window.lottie; script-src 'self' allows it. Each animation file is fetched once per slug and every
// mount gets its own parsed copy (the player edits the data it is given). If the player or a file
// cannot be loaded the host stays empty: nothing throws and nothing is logged. Layer colours come
// from the .lx-* rules in styles.css, so the files carry only fallback colours.
//
// With (prefers-reduced-motion: reduce) nothing plays: the player is stopped on the file's
// meta.static_frame (or, while a state is set, on meta.static_frames[state] when the file has one).
// The media query is watched, so a change of the setting applies to running animations at once.

const PLAYER_SRC = '/static/vendor/lottie_light.min.js';
const ANIM_DIR = '/static/anim/';
const SLUG = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const REDUCE = '(prefers-reduced-motion: reduce)';

let playerPromise = null;   // resolves to window.lottie, or null when the script failed to load
const files = new Map();    // slug -> Promise<string | null> (the file's text)

function loadPlayer() {
  if (window.lottie) return Promise.resolve(window.lottie);
  if (!playerPromise) {
    // One script element per page. A failure is kept for the rest of the page session: the
    // animations are decoration and a missing player must not cost a request per mount.
    playerPromise = new Promise((resolve) => {
      const s = document.createElement('script');
      s.src = PLAYER_SRC;
      s.async = true;
      s.addEventListener('load', () => resolve(window.lottie || null), { once: true });
      s.addEventListener('error', () => { s.remove(); resolve(null); }, { once: true });
      document.head.append(s);
    });
  }
  return playerPromise;
}

function loadFile(slug) {
  let p = files.get(slug);
  if (!p) {
    p = fetch(ANIM_DIR + slug + '.json')
      .then((r) => (r.ok ? r.text() : null))
      .catch(() => null)
      .then((text) => {
        if (text == null) files.delete(slug);   // a later mount may try again
        return text;
      });
    files.set(slug, p);
  }
  return p;
}

function motionQuery() {
  try { return typeof window.matchMedia === 'function' ? window.matchMedia(REDUCE) : null; }
  catch { return null; }
}

const isFrame = (v) => typeof v === 'number' && Number.isFinite(v);

/* mountAnim(host, slug, {loop, autoplay, staticFrame}) -> {play, pause, goToAndStop, setState, destroy}
   loop        repeat (default: the file's meta.loop, else false)
   autoplay    start playing once loaded (default true); never plays under reduced motion
   staticFrame the frame shown under reduced motion (default: the file's meta.static_frame, else 0)
   Calls made before the player and the file have loaded are kept and applied when they arrive. */
export function mountAnim(host, slug, opts = {}) {
  const o = opts || {};
  let created = null;       // the lottie AnimationItem from loadAnimation on
  let player = null;        // the same item once it has loaded (apply() waits for this)
  let meta = {};
  let destroyed = false;
  let wantPlay = o.autoplay !== false;
  let parked = null;        // null, {frame: n} (stopped there) or {byState: true} (resolved by setState's rule once loaded)
  let state = null;
  const usable = !!host && typeof host.replaceChildren === 'function';
  const mq = motionQuery();
  const reduced = () => !!(mq && mq.matches);

  function staticFrame() {
    const byState = meta.static_frames;
    if (state && byState && isFrame(byState[state])) return byState[state];
    if (isFrame(o.staticFrame)) return o.staticFrame;
    return isFrame(meta.static_frame) ? meta.static_frame : 0;
  }

  // setState's stop frame: the file's static frame for this state, except for 'retrying', which
  // (like any state the file does not list) stops on the rest frame nearest the current one.
  function stateFrame() {
    const byState = meta.static_frames;
    if (state && state !== 'retrying' && byState && isFrame(byState[state])) return byState[state];
    return nearestRest(player ? player.currentFrame : 0);
  }

  function nearestRest(frame) {
    const rests = Array.isArray(meta.rest_frames) ? meta.rest_frames.filter(isFrame) : [];
    const f = isFrame(frame) ? frame : 0;
    if (!rests.length) return Math.round(f);
    const total = player && isFrame(player.totalFrames) ? player.totalFrames : 0;
    const loops = player ? !!player.loop : false;
    const dist = (r) => {
      const d = Math.abs(f - r);
      return loops && total > 0 ? Math.min(d, total - d) : d;   // a looping file wraps round to frame 0
    };
    return rests.reduce((best, r) => (dist(r) < dist(best) ? r : best));
  }

  // Bring the player in line with the wanted state; a no-op until it has loaded.
  function apply() {
    if (!player || destroyed) return;
    if (parked && parked.byState) parked = { frame: stateFrame() };
    if (parked) player.goToAndStop(parked.frame, true);
    else if (reduced()) player.goToAndStop(staticFrame(), true);
    else if (wantPlay) player.play();
    else player.pause();
  }

  if (mq) {
    if (typeof mq.addEventListener === 'function') mq.addEventListener('change', apply);
    else if (typeof mq.addListener === 'function') mq.addListener(apply);
  }

  function clear() {
    if (mq) {
      if (typeof mq.removeEventListener === 'function') mq.removeEventListener('change', apply);
      else if (typeof mq.removeListener === 'function') mq.removeListener(apply);
    }
    const p = created;
    created = null;
    player = null;
    if (p) {
      try { p.destroy(); } catch { /* the host is emptied below either way */ }
    }
    if (usable) host.replaceChildren();
  }

  if (usable) host.setAttribute('aria-hidden', 'true');

  if (usable && SLUG.test(String(slug))) {
    Promise.all([loadPlayer(), loadFile(String(slug))]).then(([lottie, text]) => {
      if (destroyed || !lottie || text == null) return;
      let data;
      try { data = JSON.parse(text); } catch { return; }
      meta = data && typeof data.meta === 'object' && data.meta ? data.meta : {};
      const loop = typeof o.loop === 'boolean' ? o.loop : meta.loop === true;
      let item;
      try {
        item = lottie.loadAnimation({ container: host, renderer: 'svg', loop, autoplay: false, animationData: data });
      } catch {
        host.replaceChildren();
        return;
      }
      created = item;
      item.addEventListener('data_failed', () => { if (created === item) clear(); });
      const ready = () => { if (!destroyed && created === item && !player) { player = item; apply(); } };
      if (item.isLoaded) ready(); else item.addEventListener('DOMLoaded', ready);
    }).catch(() => { /* decoration only: an unexpected failure leaves the host as it is */ });
  }

  return {
    play() { parked = null; wantPlay = true; apply(); },
    pause() { parked = null; wantPlay = false; apply(); },
    goToAndStop(frame) {
      if (!isFrame(frame)) return;
      parked = { frame };
      wantPlay = false;
      apply();
    },
    /* setState(name): marks the host with data-state="<name>" (styles.css recolours the
       "retrying" state). 'running', or no name, plays again (and clears the mark when there is no
       name). A name the file lists in meta.static_frames, other than 'running' and 'retrying',
       stops on that frame ('queued' is frame 0 in research-loop); any other name, 'retrying'
       included, stops on the rest frame nearest the current one. */
    setState(name) {
      if (destroyed) return;
      state = name ? String(name) : null;
      if (usable) {
        if (state) host.setAttribute('data-state', state); else host.removeAttribute('data-state');
      }
      if (!state || state === 'running') { parked = null; wantPlay = true; }
      else { parked = { byState: true }; wantPlay = false; }
      apply();
    },
    /* Stops the player (its requestAnimationFrame loop ends with the last running animation),
       removes the svg and the data-state mark. Safe to call more than once and before loading. */
    destroy() {
      if (destroyed) return;
      destroyed = true;
      clear();
      if (usable) host.removeAttribute('data-state');
    },
  };
}
