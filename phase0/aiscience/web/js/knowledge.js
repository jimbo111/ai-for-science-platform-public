/* Knowledge screen: the knowledge graph (first, it is short) and the persisted hypothesis ledger. */
import { el, num, int, errorBox, emptyBox, pendingText, screenHead, section, table, constant, oracleChip, dropAnims } from './dom.js';
import { api } from './api.js';
import { claimCell } from './claims.js';
import { ledgerView } from './ledger.js';

// /kg stats keys in display order with their labels. `scored_objectives` counts the (domain,
// objective) cards below; `campaign_findings` counts finding nodes written by campaigns (not the
// cards) and is shown only when there are any. A key not listed here is shown after these, with
// underscores read as spaces.
const STAT_LABELS = [['nodes', 'nodes'], ['edges', 'edges'], ['claims', 'claims'], ['scored_objectives', 'scored objectives'],
  ['candidates', 'candidates'], ['domains', 'domains'], ['refuted', 'refuted'], ['campaign_findings', 'campaign findings']];
const HIDE_WHEN_ZERO = new Set(['campaign_findings']);

export const CONTENTS_NOTE = 'The graph holds only results the oracle has tested: promoted claims, refuted claims and campaign findings. '
  + 'Proposals that were never tested are not in it.';
export const CARD_SUBTITLE = 'Best mean oracle scores among candidates in promoted claims (0 to 1, higher is better)';
export const ASSUMED_NOTE = 'The oracle named on each card is the one currently configured for its domain: '
  + 'the graph does not record which oracle produced a score.';

function statLine(stats) {
  if (!stats || typeof stats !== 'object') return null;
  const known = new Map(STAT_LABELS);
  const keys = [...STAT_LABELS.map(([k]) => k), ...Object.keys(stats).filter((k) => !known.has(k))];
  const items = keys.filter((k) => stats[k] != null && !(HIDE_WHEN_ZERO.has(k) && !stats[k]))
    .map((k) => el('span', {}, `${known.get(k) || k.replace(/_/g, ' ')} `, el('b', { text: int(stats[k]) })));
  return items.length ? el('div', { class: 'meta' }, items) : null;
}

/* The card heading: '<domain> · <objective> (<oracle label>)'. A placeholder oracle's label is a
   sentence, so its heading carries the warn chip instead and the label follows as a line. */
function findingCard(f) {
  const head = `${f.domain || '?'} · ${f.objective || '?'}`;
  const o = f.oracle && typeof f.oracle === 'object' ? f.oracle : null;
  const placeholder = o && o.kind === 'placeholder';
  const title = placeholder ? el('h3', {}, `${head} `, oracleChip(o))
    : el('h3', { text: o && o.label ? `${head} (${o.label})` : head });
  return el('article', { class: 'card' }, title,
    placeholder && o.label ? el('p', { class: 'warning warn', text: String(o.label) }) : null,
    el('p', { class: 'muted', text: CARD_SUBTITLE }),
    el('ol', { class: 'claims' }, (Array.isArray(f.best) ? f.best : []).map((b) => el('li', {}, el('code', { text: String(b[0]) }), ' ', el('span', { class: 'muted', text: num(b[1]) })))));
}

/* The refuted table. A column whose value is the same on every row is dropped and its value is
   printed once above the table; the objective column is also dropped when every subject is a claim
   statement that already names its objective ('... on <objective> in <domain>'). */
function refutedTable(refuted) {
  const shared = ['domain', 'objective', 'reason'].filter((k) => constant(refuted, k));
  const named = refuted.every((r) => r.objective && String(r.subject || '').includes(` on ${r.objective}`));
  const show = (k) => !shared.includes(k) && !(k === 'objective' && named);
  const sharedLine = shared.filter((k) => refuted[0][k] && !(k === 'objective' && named))
    .map((k) => el('span', {}, `${k} `, el('b', { text: String(refuted[0][k]) })));
  return el('div', {}, el('h3', { text: 'Refuted on held-out replication' }),
    sharedLine.length ? el('div', { class: 'meta' }, sharedLine) : null,
    table([show('domain') && { label: 'domain', render: (r) => r.domain || '—' },
      { label: 'subject', render: (r) => claimCell(r.subject) },
      show('objective') && { label: 'objective', render: (r) => r.objective || '—' },
      show('reason') && { label: 'reason', render: (r) => r.reason || '—' }].filter(Boolean),
    refuted.map((r) => ({ data: r })), 'Refuted subjects'));
}

export function kgView(kg) {
  const findings = Array.isArray(kg.findings) ? kg.findings : [];
  const refuted = Array.isArray(kg.refuted) ? kg.refuted : [];
  const assumed = findings.some((f) => f && f.oracle && f.oracle.assumed);
  return el('div', { class: 'stack' }, statLine(kg.stats),
    el('p', { class: 'muted', text: CONTENTS_NOTE }),
    findings.length ? el('div', { class: 'card-grid' }, findings.map(findingCard)) : emptyBox('No scored objectives in the knowledge graph yet.'),
    assumed ? el('p', { class: 'muted', text: ASSUMED_NOTE }) : null,
    refuted.length ? refutedTable(refuted) : null);
}

const two = (n) => String(n).padStart(2, '0');
// Local wall-clock time of `ms` as hh:mm:ss.
export const clockTime = (ms) => { const d = new Date(ms); return `${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`; };

/* The screen. refresh() re-fetches both sections and returns a promise that settles once both have
   rendered (a failed fetch renders an error box, and the graph's time line says the refresh
   failed; the promise never rejects). The Refresh button is disabled while a refresh runs. A response older than
   the latest refresh is dropped, so a slow earlier fetch cannot overwrite a newer one. open(arg)
   keeps the route argument ('#knowledge/<arg>', '' without one) and passes it to ledgerView as its
   second argument, the ledger's initial filter. */
export function renderKnowledge(main) {
  const ledgerSlot = el('div', {}, pendingText('Loading ledger…'));
  const kgSlot = el('div', {}, pendingText('Loading knowledge graph…'));
  const updated = el('span', { text: 'Not loaded yet' });
  const refreshBtn = el('button', { type: 'button', class: 'link' }, 'Refresh');
  const kgSection = section('Knowledge graph', kgSlot);
  kgSection.firstChild.append(el('p', { class: 'meta kg-updated' }, updated, ' · ', refreshBtn));
  main.append(screenHead('Knowledge', 'What has been tested so far: the knowledge graph and the hypothesis ledger, both saved in the data directory.'),
    kgSection, section('Hypothesis ledger', ledgerSlot));
  let route = '';
  let seq = 0;
  const refresh = () => {
    const mine = ++seq;
    const current = () => mine === seq;
    refreshBtn.disabled = true;
    const kgDone = api('/kg').then((k) => {
      if (!current()) return;
      kgSlot.replaceChildren(kgView(k || {}));
      updated.textContent = `Updated ${clockTime(Date.now())}`;
    }).catch((err) => {
      if (!current()) return;
      kgSlot.replaceChildren(errorBox(err.message));
      updated.textContent = `Refresh failed ${clockTime(Date.now())}`;
    });
    const ledgerDone = api('/ledger').then((l) => { if (current()) { dropAnims(ledgerSlot); ledgerSlot.replaceChildren(ledgerView(l || {}, route)); } })
      .catch((err) => { if (current()) ledgerSlot.replaceChildren(errorBox(err.message)); });
    return Promise.all([kgDone, ledgerDone]).then(() => { if (current()) refreshBtn.disabled = false; });
  };
  refreshBtn.addEventListener('click', refresh);
  const open = (arg) => { route = typeof arg === 'string' ? arg : ''; };
  return { refresh, open };
}
