/* Knowledge screen: the knowledge graph (first, it is short) and the persisted hypothesis ledger. */
import { el, num, int, isNum, errorBox, emptyBox, pendingText, screenHead, section, table, constant, oracleChip, dropAnims } from './dom.js';
import { api } from './api.js';
import { claimCell } from './claims.js';
import { ledgerView } from './ledger.js';
import { animOnce } from './results.js';

/* The stat tiles: [/kg stats key, label, title]. Five tiles, in this order; `scored_objectives`
   counts the (domain, objective) cards below. A key the payload lacks has no tile. nodes, edges
   and campaign_findings (finding nodes written by campaigns) are counted in the sentence under the
   tiles instead (contentsNote). A key listed in neither place gets a tile after these, with
   underscores read as spaces. */
const TILES = [['claims', 'claims'], ['refuted', 'refuted'], ['scored_objectives', 'objectives', 'scored objectives'],
  ['candidates', 'candidates'], ['domains', 'domains']];
const IN_SENTENCE = new Set(['nodes', 'edges', 'campaign_findings']);

export const CONTENTS_REST = 'only results the oracle has tested';
export const CONTENTS_KINDS = 'promoted claims, refuted claims and campaign findings';
export const NEVER_TESTED = 'Proposals that were never tested are not in it.';
export const CARD_SUBTITLE = 'Best mean oracle scores among candidates in promoted claims (0 to 1, higher is better)';
export const ASSUMED_NOTE = 'The oracle named on each card is the one currently configured for its domain: '
  + 'the graph does not record which oracle produced a score.';
export const GRAPH_EMPTY = 'No promoted claims in the graph yet. A run that promotes a claim adds one.';
export const NOTHING_YET = 'Nothing has been tested yet.';

const counted = (n, one, many) => `${int(n)} ${n === 1 ? one : many}`;
/* The sentence under the tiles: 'The graph holds 16 nodes and 23 edges: only results the oracle has
   tested (promoted claims, ...). Proposals that were never tested are not in it.', without the
   counts when the payload has none, and a last sentence for campaign findings when there are any. */
export function contentsNote(stats) {
  const s = stats && typeof stats === 'object' ? stats : {};
  const holds = [isNum(s.nodes) && counted(s.nodes, 'node', 'nodes'), isNum(s.edges) && counted(s.edges, 'edge', 'edges')].filter(Boolean);
  const lead = holds.length ? `The graph holds ${holds.join(' and ')}: ${CONTENTS_REST} (${CONTENTS_KINDS}).`
    : `The graph holds ${CONTENTS_REST}: ${CONTENTS_KINDS}.`;
  const findings = isNum(s.campaign_findings) && s.campaign_findings > 0
    ? ` ${s.campaign_findings === 1 ? '1 of the nodes is a campaign finding' : `${int(s.campaign_findings)} of the nodes are campaign findings`}.` : '';
  return `${lead} ${NEVER_TESTED}${findings}`;
}

/* A shortened label keeps the rest of its title as visually hidden text ('scored ' before
   'objectives'), so assistive technology reads the whole name. */
function shortLabel(label, title) {
  const at = title ? title.lastIndexOf(label) : -1;
  return at > 0 ? [el('span', { class: 'sr-only', text: title.slice(0, at) }), label] : [label];
}
function statLine(stats) {
  if (!stats || typeof stats !== 'object') return null;
  const listed = new Set(TILES.map(([k]) => k));
  const tiles = [...TILES, ...Object.keys(stats).filter((k) => !listed.has(k) && !IN_SENTENCE.has(k)).map((k) => [k, k.replace(/_/g, ' ')])];
  const items = tiles.filter(([k]) => stats[k] != null)
    .map(([k, label, title]) => el('div', { class: 'stat', title: title || null }, el('span', { class: 'n', text: int(stats[k]) }), ' ',
      el('span', { class: 'l' }, ...shortLabel(label, title))));
  return items.length ? el('div', { class: 'stats kg-stats', role: 'group', 'aria-label': 'Knowledge graph counts' }, items) : null;
}

/* The card heading: '<domain> · <objective>' and the oracle label (dom.js oracleChip, the same
   pill as in the ledger; its full label is the pill's title). A placeholder oracle's full label
   also follows as a warning line, since it changes how the scores read. */
function findingCard(f) {
  const head = `${f.domain || '?'} · ${f.objective || '?'}`;
  const o = f.oracle && typeof f.oracle === 'object' ? f.oracle : null;
  const placeholder = o && o.kind === 'placeholder';
  const title = o ? el('h3', {}, `${head} `, oracleChip(o)) : el('h3', { text: head });
  return el('article', { class: 'card kg-card' }, title,
    placeholder && o.label ? el('p', { class: 'warning warn', text: String(o.label) }) : null,
    el('p', { class: 'muted', text: CARD_SUBTITLE }),
    el('ol', { class: 'claims kg-best' }, (Array.isArray(f.best) ? f.best : []).map((b) => el('li', {},
      el('code', { text: String(b[0]) }), ' ', el('span', { class: 'kg-score', text: num(b[1]) })))));
}

/* The refuted table. A column whose value is the same on every row is dropped and its value is
   printed once above the table; the objective column is also dropped when every subject is a claim
   statement that already names its objective ('... on <objective> in <domain>'). Each column's
   cells carry a class (kg-c-<key>): only the subject wraps anywhere (styles.css). */
function refutedTable(refuted) {
  const shared = ['domain', 'objective', 'reason'].filter((k) => constant(refuted, k));
  const named = refuted.every((r) => r.objective && String(r.subject || '').includes(` on ${r.objective}`));
  const show = (k) => !shared.includes(k) && !(k === 'objective' && named);
  const sharedLine = shared.filter((k) => refuted[0][k] && !(k === 'objective' && named))
    .map((k) => el('span', {}, `${k} `, el('b', { text: String(refuted[0][k]) })));
  return el('div', { class: 'kg-refuted' }, el('h3', { text: 'Refuted on held-out replication' }),
    sharedLine.length ? el('div', { class: 'meta' }, sharedLine) : null,
    table([show('domain') && { label: 'Domain', cls: 'kg-c-domain', render: (r) => r.domain || '—' },
      { label: 'Subject', cls: 'kg-c-subject', render: (r) => claimCell(r.subject) },
      show('objective') && { label: 'Objective', cls: 'kg-c-objective', render: (r) => r.objective || '—' },
      show('reason') && { label: 'Reason', cls: 'kg-c-reason', render: (r) => r.reason || '—' }].filter(Boolean),
    refuted.map((r) => ({ data: r })), 'Refuted subjects', { stack: true }));
}

const findingsOf = (kg) => (kg && Array.isArray(kg.findings) ? kg.findings : []);
const refutedOf = (kg) => (kg && Array.isArray(kg.refuted) ? kg.refuted : []);
/* True when the graph has something to show: a scored objective or a refuted subject. */
export const graphHasContent = (kg) => findingsOf(kg).length > 0 || refutedOf(kg).length > 0;

export function kgView(kg) {
  const findings = findingsOf(kg);
  const refuted = refutedOf(kg);
  const assumed = findings.some((f) => f && f.oracle && f.oracle.assumed);
  return el('div', { class: 'stack kg' }, statLine(kg && kg.stats),
    el('p', { class: 'muted kg-contents', text: contentsNote(kg && kg.stats) }),
    findings.length ? el('div', { class: 'card-grid kg-cards' }, findings.map(findingCard)) : emptyBox(GRAPH_EMPTY),
    assumed ? el('p', { class: 'muted', text: ASSUMED_NOTE }) : null,
    refuted.length ? refutedTable(refuted) : null);
}

/* The one empty state of the screen, while nothing has been tested: no ledger entry and nothing in
   the graph. It stands in for both sections, with the empty-ledger mark. */
export function nothingView() {
  return emptyBox([`${NOTHING_YET} `, el('a', { href: '#research' }, 'Start a research run'),
    '; its results appear here as a ledger and a knowledge graph.'], (host) => animOnce(host, 'empty-ledger'));
}

const two = (n) => String(n).padStart(2, '0');
// Local wall-clock time of `ms` as hh:mm:ss.
export const clockTime = (ms) => { const d = new Date(ms); return `${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`; };

/* The screen. refresh() re-fetches both sections and returns a promise that settles once both have
   rendered (a failed fetch renders an error box in its own section, and the graph's time line says
   the refresh failed; the promise never rejects). The Refresh button is disabled while a refresh
   runs. A response older than the latest refresh is dropped, so a slow earlier fetch cannot
   overwrite a newer one.
   While the ledger has no entry and the graph shows nothing, both sections are hidden and one
   empty state (nothingView) stands under the page header. A result that could still be part of
   that state (an empty ledger, an empty graph) is drawn only once the other fetch has settled, so
   whichever arrives first, the screen never shows the two per-section empty boxes on the way. A
   result that rules it out is drawn at once.
   open(arg) keeps the route argument ('#knowledge/<arg>', '' without one) and passes it to
   ledgerView as its second argument, the ledger's initial filter. */
export function renderKnowledge(main) {
  const ledgerSlot = el('div', {}, pendingText('Loading ledger…'));
  const kgSlot = el('div', {}, pendingText('Loading knowledge graph…'));
  const nothingSlot = el('div', { class: 'kg-nothing', hidden: true });
  const updated = el('span', { text: 'Not loaded yet' });
  const refreshBtn = el('button', { type: 'button', class: 'link' }, 'Refresh');
  const kgSection = section('Knowledge graph', kgSlot);
  kgSection.firstChild.append(el('p', { class: 'meta kg-updated' }, updated, refreshBtn));
  const ledgerSection = section('Hypothesis ledger', ledgerSlot);
  main.append(screenHead('Knowledge', 'What has been tested so far: the knowledge graph and the hypothesis ledger, both saved in the data directory.'),
    nothingSlot, kgSection, ledgerSection);
  let route = '';
  let seq = 0;
  const showNothing = (on) => {
    kgSection.hidden = on;
    ledgerSection.hidden = on;
    if (!on) {
      if (nothingSlot.hidden) return;
      dropAnims(nothingSlot);
      nothingSlot.replaceChildren();
      nothingSlot.hidden = true;
      kgSlot.replaceChildren(pendingText('Loading knowledge graph…'));
      ledgerSlot.replaceChildren(pendingText('Loading ledger…'));
      return;
    }
    for (const slot of [kgSlot, ledgerSlot]) { dropAnims(slot); slot.replaceChildren(); }
    if (nothingSlot.hidden) { nothingSlot.replaceChildren(nothingView()); nothingSlot.hidden = false; }
  };
  const refresh = () => {
    const mine = ++seq;
    const current = () => mine === seq;
    refreshBtn.disabled = true;
    const got = { kg: null, ledger: null };        // { ok: true, body } | { ok: false, err }, once settled
    const drawn = { kg: false, ledger: false };
    const drawKg = () => {
      const r = got.kg;
      if (r.ok) {
        kgSlot.replaceChildren(kgView(r.body));
        updated.textContent = `Updated ${clockTime(Date.now())}`;
      } else {
        kgSlot.replaceChildren(errorBox(r.err.message));
        updated.textContent = `Refresh failed ${clockTime(Date.now())}`;
      }
    };
    const drawLedger = () => {
      const r = got.ledger;
      dropAnims(ledgerSlot);
      ledgerSlot.replaceChildren(r.ok ? ledgerView(r.body, route) : errorBox(r.err.message));
    };
    const paint = () => {
      if (!current()) return;
      const { kg, ledger } = got;
      const kgEmpty = kg && kg.ok && !graphHasContent(kg.body);
      const ledgerEmpty = ledger && ledger.ok && !(Array.isArray(ledger.body.entries) && ledger.body.entries.length);
      if ((kgEmpty && !ledger) || (ledgerEmpty && !kg)) return;     // wait for the other one
      if (kgEmpty && ledgerEmpty) {
        showNothing(true);
        updated.textContent = `Updated ${clockTime(Date.now())}`;
        return;
      }
      showNothing(false);
      if (kg && !drawn.kg) { drawn.kg = true; drawKg(); }
      if (ledger && !drawn.ledger) { drawn.ledger = true; drawLedger(); }
    };
    const settle = (key, p) => p.then((body) => { got[key] = { ok: true, body: body || {} }; },
      (err) => { got[key] = { ok: false, err }; }).then(paint);
    return Promise.all([settle('kg', api('/kg')), settle('ledger', api('/ledger'))])
      .then(() => { if (current()) refreshBtn.disabled = false; });
  };
  refreshBtn.addEventListener('click', refresh);
  const open = (arg) => { route = typeof arg === 'string' ? arg : ''; };
  return { refresh, open };
}
