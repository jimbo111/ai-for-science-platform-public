/* About screen: what the server is running (the effective models, the oracle, the config line),
   where its data lives (corpus file and counts, data directory name), the recent run-log activity
   (GET /log) and the commands only the command line offers.

   The settings part is drawn from the /health payload that health.js loads: lastHealth() when the
   screen first renders, then again on every 'health:update' event (null there means the server is
   not ready or unreachable: the last payload shown stays on screen, and before any payload the
   pending text becomes NOT_ANSWERING, or TOKEN_NEEDED when the server refused the load for want
   of an API token). Recent activity is fetched again every time the screen is
   shown (the router's refresh). Under demo mode (no language model) a sentence under the table
   says what that means. The raw configuration line sits in a closed disclosure. */
import { el, int, errorBox, emptyBox, pendingText, screenHead, section, table } from './dom.js';
import { api } from './api.js';
import { lastHealth, needsToken, egressSides } from './health.js';

export const LOG_ROWS = 20;
export const NOT_ANSWERING = 'The server has not reported its settings yet (it may be starting or unreachable). This section fills in when it does.';
export const TOKEN_NEEDED = 'This server needs an API token before it reports its settings. Reload the page to enter it.';
export const DEMO_ABOUT = 'No language model is connected ("stub"). Answers and hypotheses are built from sentences '
  + 'copied from the papers. To connect a model, see "Connect a local model (Ollama)" in phase0/README.md.';
/* 'To use your own papers, set AISCI_CORPUS (see "Use your own papers" in the README).' */
export const ownPapers = () => el('p', { class: 'muted' }, 'To use your own papers, set ', el('code', { text: 'AISCI_CORPUS' }),
  ' (see "Use your own papers" in the README).');

/* "stub (requested llm)" when the component that runs differs from the one the settings asked for. */
const effective = (value, requested) =>
  `${value || '?'}` + (requested && value && requested !== value ? ` (requested ${requested})` : '');

/* The rows of the "What is running" table: a plain label, the effective value, and whether that
   side sends data off this machine ('—' where the payload does not say). */
export function privacyRows(p) {
  const off = (flag) => (flag == null ? '—' : (flag ? 'yes' : 'no'));
  return [
    { label: 'Language model', desc: 'writes answers and hypotheses', value: effective(p.llm), off: off(p.llm_external) },
    { label: 'Embeddings', desc: 'turn text into vectors for search by meaning', value: effective(p.embed), off: off(p.embed_external) },
    { label: 'Claim check', desc: 'checks each answer sentence against its cited passage', value: effective(p.verify, p.verify_requested), off: '—' },
    { label: 'Reranker', desc: 'reorders search results', value: effective(p.rerank, p.rerank_requested) + (p.rerank_error ? ` (failed to load: ${p.rerank_error})` : ''), off: '—' },
    { label: 'Vector store', desc: 'holds the search index', value: p.store_external ? 'remote' : 'local', off: off(p.store_external) },
    { label: 'Oracle', desc: 'the simulator that scores candidates in Research', value: effective(p.sim), off: '—' },
  ];
}

/* The settings part for one /health payload. */
export function settingsView(h) {
  const p = (h && h.privacy) || {};
  const sides = egressSides(p);
  const rows = privacyRows(p);
  const corpus = (h && h.corpus) || {};
  const chunks = corpus.chunks != null ? corpus.chunks : h && h.chunks;
  return el('div', { class: 'stack' },
    el('p', { text: sides.length ? `Data leaves this machine: ${sides.join(', ')}.` : 'Nothing is sent off this machine.' }),
    table([{ label: 'Component', render: (r) => r.label }, { label: 'What it does', render: (r) => el('span', { class: 'muted', text: r.desc || '' }) },
      { label: 'Running', render: (r) => el('code', { text: r.value }) },
      { label: 'Sends data off this machine', render: (r) => r.off }], rows.map((r) => ({ data: r })), 'What is running'),
    p.llm === 'stub' ? el('p', { class: 'demo-about', text: DEMO_ABOUT }) : null,
    h && h.config ? el('details', { class: 'raw-config' }, el('summary', { text: 'Show the raw configuration' }),
      el('p', { class: 'muted', text: 'As the server logged it at start:' }), el('code', { text: String(h.config) })) : null,
    el('div', { class: 'meta' },
      el('span', {}, 'Corpus file ', el('b', { text: corpus.source ? String(corpus.source) : '—' })),
      el('span', {}, 'Papers ', el('b', { text: int(corpus.papers) })),
      el('span', {}, 'Passages ', el('b', { text: int(chunks) })),
      el('span', {}, 'Data directory ', el('b', { text: h && h.data_dir ? String(h.data_dir) : '—' }))),
    ownPapers());
}

/* A run-log time (epoch seconds) in the viewer's local date and time, without seconds; '—' when
   the event had none. */
export function localTime(ts) {
  if (!(typeof ts === 'number' && isFinite(ts))) return '—';
  return new Date(ts * 1000).toLocaleString(undefined, { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}
/* Run-log event names (governance/provenance.py records) as words; an unknown one prints as it is. */
export const EVENT_LABELS = { index: 'Corpus indexed', ask: 'Question answered', hypothesize: 'Hypotheses generated',
  program: 'Research run', program_round: 'Research round', program_proposer_error: 'Proposer error',
  discover: 'Screening loop', campaign: 'Campaign', federated_frontier: 'Federated run', review: 'Review recorded',
  gate_decision: 'Gate decision', design: 'Experiment designed', preregister: 'Design pre-registered',
  portfolio_fdr: 'False-discovery check' };
export const eventLabel = (e) => (Object.hasOwn(EVENT_LABELS, e) ? EVENT_LABELS[e] : String(e || '—'));
/* A summary's 'key=number' pairs as words: 'papers=67708, chunks=67708, fulltext_chunks=0' reads
   'papers 67,708, passages 67,708, no full text'. A key without a word of its own has its
   underscores turned to spaces; anything else is left as it is. */
const SUMMARY_WORDS = { chunks: 'passages', fulltext_chunks: 'full-text passages' };
export const summaryText = (s) => String(s || '').replace(/\b([a-z][a-z_]*)=(\d+)\b/g, (_, k, v) => {
  if (k === 'fulltext_chunks' && Number(v) === 0) return 'no full text';
  const word = Object.hasOwn(SUMMARY_WORDS, k) ? SUMMARY_WORDS[k] : k.replace(/_/g, ' ');
  return `${word} ${Number(v).toLocaleString('en-US')}`;
});

/* The recent-activity table, newest first (GET /log answers oldest first). */
export function activityView(rows) {
  const list = Array.isArray(rows) ? rows.slice().reverse() : [];
  if (!list.length) return emptyBox('No activity logged yet.');
  return table([{ label: 'When', render: (r) => localTime(r.ts) }, { label: 'Event', render: (r) => eventLabel(r.event) },
    { label: 'Summary', render: (r) => summaryText(r.summary) }], list.map((r) => ({ data: r || {} })), 'Recent activity');
}

/* Commands the web interface does not offer, one line each (`aiscience help <command>` has the
   rest). A `--flag` in a description is shown as code. */
export const CLI_COMMANDS = [
  ['discover', 'Run one in-silico screening loop on the configured simulator.'],
  ['campaign', 'Screen several domains with significance, replication and safety gates.'],
  ['federated', 'Simulate several private sites pooling findings under a shared false-discovery limit.'],
  ['review', 'Record a human review (approve or reject) of a promoted claim; --list shows the claims awaiting one.'],
  ['log', 'Show the most recent run-log entries (the activity above, in full).'],
];
const withCode = (line) => String(line).split(/(--[a-z-]+)/).map((part) => (/^--[a-z-]+$/.test(part) ? el('code', { text: part }) : part));
export function cliView() {
  return el('div', { class: 'stack' },
    el('ul', {}, CLI_COMMANDS.map(([name, line]) => el('li', {}, el('code', { text: `aiscience ${name}` }), ': ', ...withCode(line)))),
    el('p', { class: 'muted' }, 'Run ', el('code', { text: 'aiscience help <command>' }), ' to see a command\u2019s options.'));
}

export function renderAbout(main) {
  const settingsSlot = el('div', {}, pendingText('Waiting for the server…'));
  const logSlot = el('div', {}, pendingText('Loading activity…'));
  main.append(screenHead('About', 'What this server is running, where its data lives, and what it has done recently.'),
    section('What is running', settingsSlot), section('Recent activity', logSlot), section('More on the command line', cliView()));
  let drawn = false;
  const draw = (h) => {
    if (h) { settingsSlot.replaceChildren(settingsView(h)); drawn = true; }
    else if (!drawn) settingsSlot.replaceChildren(pendingText(needsToken() ? TOKEN_NEEDED : NOT_ANSWERING));
  };
  if (lastHealth() || needsToken()) draw(lastHealth());
  document.addEventListener('health:update', (e) => draw(e.detail));
  const refresh = () => {
    api(`/log?n=${LOG_ROWS}`).then((rows) => logSlot.replaceChildren(activityView(rows)))
      .catch((err) => logSlot.replaceChildren(errorBox(err.message)));
  };
  return { refresh };
}
