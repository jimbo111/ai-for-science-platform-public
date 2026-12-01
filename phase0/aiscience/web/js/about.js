/* About screen: what the server is running (a trust notice first, then the effective models and
   the oracle, the raw config line in a closed disclosure), its data (corpus file and counts,
   whether abstracts are included, data directory name, where the run log is kept), the recent
   run-log activity (GET /log) under a line saying what the run log keeps, and the commands only
   the command line offers.

   The settings and data parts are drawn from the /health payload that health.js loads:
   lastHealth() when the screen first renders, then again on every 'health:update' event. Null
   there means the server is not ready or unreachable: the last payload shown stays on screen
   under the line 'Last reported at HH:MM; the server is not answering now.' (removed by the next
   payload); before any payload the pending text becomes NOT_ANSWERING, or TOKEN_NEEDED with an
   'Enter token' button (api.js reopenToken) when the server refused the load for want of an API
   token. Recent activity is fetched again every time the screen is shown (the router's
   refresh). Under demo mode (no language model) a neutral note says what that means. */
import { el, int, errorBox, emptyBox, pendingText, screenHead, section, table, chip } from './dom.js';
import { api, reopenToken } from './api.js';
import { lastHealth, needsToken, egressSides } from './health.js';

export const LOG_ROWS = 20;
export const NOT_ANSWERING = 'The server has not reported its settings yet (it may be starting or unreachable). This section fills in when it does.';
export const TOKEN_NEEDED = 'This server needs an API token before it reports its settings.';
export const TOKEN_NEEDED_LOG = 'This server needs an API token before it shows its activity.';
export const DEMO_ABOUT = 'No language model is connected ("stub"). Answers and hypotheses are built from sentences '
  + 'copied from the papers. To connect a model, see "Connect a local model (Ollama)" in phase0/README.md.';
export const NOT_REPORTED = 'not reported by the server';
export const LOCAL = 'no (runs on this machine)';
/* 'To use your own papers, set AISCI_CORPUS (see "Use your own papers" in the README).' */
export const ownPapers = () => el('p', { class: 'muted' }, 'To use your own papers, set ', el('code', { text: 'AISCI_CORPUS' }),
  ' (see "Use your own papers" in the README).');

/* "stub (requested llm)" when the component that runs differs from the one the settings asked for. */
const effective = (value, requested) =>
  `${value || '?'}` + (requested && value && requested !== value ? ` (requested ${requested})` : '');

/* The rows of the "What is running" table: a plain label, what the component does, the effective
   value, and whether that side sends data off this machine: 'yes' / 'no' from the payload's
   flag, LOCAL for a component that always runs here (the reranker, the oracle, a claim check
   that does not use the language model), and '—' where the payload does not say. */
export function privacyRows(p) {
  const off = (flag) => (flag == null ? '—' : (flag ? 'yes' : 'no'));
  const verifyOff = p.verify === 'llm' ? off(p.llm_external) : (p.verify ? LOCAL : '—');
  return [
    { label: 'Language model', desc: 'writes answers and hypotheses', value: effective(p.llm), off: off(p.llm_external) },
    { label: 'Embeddings', desc: 'turn text into vectors for search by meaning', value: effective(p.embed), off: off(p.embed_external) },
    { label: 'Claim check', desc: 'checks each answer sentence against its cited passage', value: effective(p.verify, p.verify_requested), off: verifyOff },
    { label: 'Reranker', desc: 'reorders search results', value: effective(p.rerank, p.rerank_requested) + (p.rerank_error ? ` (failed to load: ${p.rerank_error})` : ''), off: LOCAL },
    { label: 'Vector store', desc: 'holds the search index', value: p.store_external ? 'remote' : 'local', off: off(p.store_external) },
    { label: 'Oracle', desc: 'the simulator that scores candidates in Research', value: effective(p.sim), off: LOCAL },
  ];
}
/* The Running cell: the value as code, glossed in words where it is not a model's name ('stub' is
   the built-in stand-in; 'none' reads 'off'). */
function runningCell(value) {
  const v = String(value);
  if (v === 'none') return el('span', { text: 'off' });
  if (/^stub\b/.test(v)) return [el('code', { text: v }), el('span', { class: 'gloss', text: 'built-in stand-in, no model' })];
  return el('code', { text: v });
}
function offCell(off) {
  if (off === 'yes') return chip('yes', 'chip-warn');
  if (off === LOCAL) return ['no', el('span', { class: 'gloss', text: ' (runs on this machine)' })];
  return off;
}
/* The trust notice that opens 'What is running': calm when no component sends data out, warn
   naming the sides that do. */
export function trustNotice(p, count) {
  const sides = egressSides(p);
  if (sides.length) {
    return el('div', { class: 'warning warn', role: 'note' }, el('b', { text: `Data leaves this machine: ${sides.join(', ')}.` }),
      el('span', { text: 'The rows marked yes below send text to another host.' }));
  }
  return el('div', { class: 'warning calm', role: 'note' }, el('b', { text: 'Nothing is sent off this machine.' }),
    el('span', { text: `All ${count} components below run locally.` }));
}
/* The settings part for one /health payload: the trust notice, the demo-mode note, the
   components table (with a footnote when a side was not reported) and the raw configuration,
   one code line per ' | '-separated part. */
export function settingsView(h) {
  const p = (h && h.privacy) || {};
  const rows = privacyRows(p);
  const comps = table([
    { label: 'Component', cls: 'comp', render: (r) => [el('span', { class: 'comp-label', text: r.label }), el('span', { class: 'comp-desc', text: r.desc || '' })] },
    { label: 'Running', cls: 'run', render: (r) => runningCell(r.value) },
    { label: 'Leaves this machine', cls: 'off', render: (r) => offCell(r.off) }], rows.map((r) => ({ data: r })), 'What is running');
  comps.classList.add('components');
  const tbl = comps.querySelector('table');
  if (tbl) tbl.prepend(el('caption', { class: 'sr-only', text: 'Each component, what is running, and whether it sends data off this machine' }));
  const config = h && h.config ? String(h.config) : '';
  return el('div', { class: 'stack' },
    trustNotice(p, rows.length),
    p.llm === 'stub' ? el('div', { class: 'warning note demo-about', role: 'note' }, el('b', { text: 'Demo mode' }), el('span', { text: DEMO_ABOUT })) : null,
    el('div', { class: 'stale-slot' }),
    comps,
    rows.some((r) => r.off === '—') ? el('p', { class: 'help', text: `— ${NOT_REPORTED}` }) : null,
    config ? el('details', { class: 'raw-config' }, el('summary', { text: 'Show the raw configuration' }),
      el('div', { class: 'config-lines' }, el('p', { class: 'muted', text: 'As the server logged it at start:' }),
        config.split(' | ').map((part) => el('code', { text: part })))) : null);
}
/* The Data part: corpus file, counts, whether abstracts are included, the data directory, the run
   log (RUN_LOG_ROW), how to use other papers and a link to the Library. */
export const RUN_LOG_ROW = 'kept in the data directory';
export function dataView(h) {
  const corpus = (h && h.corpus) || {};
  const chunks = corpus.chunks != null ? corpus.chunks : h && h.chunks;
  const abstracts = corpus.titles_only === true ? 'not included in this copy (see papers/DATA-NOTICE.md)'
    : (corpus.titles_only === false ? 'included' : '—');
  const row = (term, value) => [el('dt', { text: term }), el('dd', {}, value)];
  return el('div', { class: 'stack' },
    el('dl', { class: 'dl-grid data-grid' },
      row('Corpus file', el('code', { text: corpus.source ? String(corpus.source) : '—' })),
      row('Papers', int(corpus.papers)),
      row('Passages', int(chunks)),
      row('Abstracts', abstracts),
      row('Data directory', el('code', { text: h && h.data_dir ? String(h.data_dir) : '—' })),
      row('Run log', RUN_LOG_ROW)),
    el('div', { class: 'data-more' }, ownPapers(), el('p', {}, el('a', { href: '#library', text: 'Browse the corpus in Library' }))));
}

/* A run-log time (epoch seconds) in the viewer's local date and time, without seconds; '—' when
   the event had none. */
export function localTime(ts) {
  if (!(typeof ts === 'number' && isFinite(ts))) return '—';
  return new Date(ts * 1000).toLocaleString(undefined, { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}
/* The same time, short: 'Today 20:19', 'Yesterday 20:19', 'Nov 28 20:19' in the current year,
   'Nov 28, 2025 20:19' before it (24-hour clock). */
export function shortTime(ts, now = Date.now()) {
  if (!(typeof ts === 'number' && isFinite(ts))) return '—';
  const d = new Date(ts * 1000);
  const today = new Date(now);
  const hm = d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', hourCycle: 'h23' });
  const day = (x) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const diff = Math.round((day(today) - day(d)) / 86400000);
  if (diff === 0) return `Today ${hm}`;
  if (diff === 1) return `Yesterday ${hm}`;
  const date = d.toLocaleDateString(undefined, d.getFullYear() === today.getFullYear()
    ? { month: 'short', day: 'numeric' } : { year: 'numeric', month: 'short', day: 'numeric' });
  return `${date} ${hm}`;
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

/* The recent-activity table, newest first (GET /log answers oldest first). The time shows short
   (shortTime) with the full date and time as its title and as visually hidden text. When the
   server sent LOG_ROWS entries a line says how to see more.
   Phones (760 px and below, styles.css): each row is 'time  event' on one line with the summary
   under it, and only the first PHONE_ROWS rows show: the rest carry the class 'activity-extra'
   and a 'Show N more' button (button.activity-more, aria-expanded; 'Show fewer' once open) sets
   data-expanded on the wrapper. Wider screens show every row and no button. */
export const LOG_MORE_COMMAND = 'aiscience log -n 100';
export const PHONE_ROWS = 8;
export const RUN_LOG_NOTE = 'Questions, goals and reviews are saved in the run log in the data directory on this machine.';
export function activityView(rows) {
  const list = Array.isArray(rows) ? rows.slice().reverse() : [];
  if (!list.length) return emptyBox('No activity logged yet.');
  const when = (r) => {
    const full = localTime(r.ts);
    return [el('span', { 'aria-hidden': 'true', title: full, text: shortTime(r.ts) }), el('span', { class: 'sr-only', text: full })];
  };
  const tbl = table([{ label: 'When', cls: 'shrink', render: when }, { label: 'Event', cls: 'shrink event', render: (r) => eventLabel(r.event) },
    { label: 'Summary', cls: 'summary', render: (r) => summaryText(r.summary) }], list.map((r) => ({ data: r || {} })), 'Recent activity');
  tbl.classList.add('activity');
  const trs = [...tbl.querySelectorAll('tbody tr')];
  const extra = trs.slice(PHONE_ROWS);
  let toggle = null;
  if (extra.length) {
    extra.forEach((tr) => tr.classList.add('activity-extra'));
    const label = (open) => (open ? 'Show fewer' : `Show ${extra.length} more`);
    toggle = el('button', { type: 'button', class: 'link activity-more', 'aria-expanded': 'false', onclick: () => {
      const open = toggle.getAttribute('aria-expanded') !== 'true';
      toggle.setAttribute('aria-expanded', String(open));
      toggle.textContent = label(open);
      if (open) tbl.dataset.expanded = ''; else delete tbl.dataset.expanded;
    } }, label(false));
  }
  if (list.length < LOG_ROWS && !toggle) return tbl;
  return el('div', { class: 'stack activity-stack' }, tbl, toggle,
    list.length >= LOG_ROWS ? el('p', { class: 'help' }, `Showing the latest ${LOG_ROWS} entries. `,
      el('code', { text: LOG_MORE_COMMAND }), ' prints more.') : null);
}

/* Commands the web interface does not offer, one line each (`aiscience help <command>` has the
   rest), as a term/description grid in a closed disclosure. A flag ('--list', '-n') in a
   description is shown as code. */
export const CLI_COMMANDS = [
  ['discover', 'Run one in-silico screening loop on the configured simulator.'],
  ['campaign', 'Screen several domains with significance, replication and safety gates.'],
  ['federated', 'Simulate several private sites pooling findings under a shared false-discovery limit.'],
  ['review', 'Record a human review (approve or reject) of a promoted claim; --list shows the claims awaiting one.'],
  ['log', 'Show the most recent run-log entries (the activity above, with -n for more).'],
];
// A flag starts after a space or at the start ('-n', '--list'); 'in-silico' is not one.
const FLAG = /(?<=^|\s)(--?[a-z][a-z-]*)(?=$|[\s.,;:)])/;
const withCode = (line) => String(line).split(FLAG).map((part, i) => (i % 2 ? el('code', { text: part }) : part)).filter((part) => part !== '');
export function cliView() {
  return el('details', { class: 'cli-more' }, el('summary', { text: `More on the command line (${CLI_COMMANDS.length} commands)` }),
    el('div', { class: 'stack' },
      el('dl', { class: 'cli' }, CLI_COMMANDS.flatMap(([name, line]) => [el('dt', {}, el('code', { text: `aiscience ${name}` })), el('dd', {}, ...withCode(line))])),
      el('p', { class: 'muted' }, 'Run ', el('code', { text: 'aiscience help <command>' }), ' to see a command’s options.')));
}

const clock = (ms) => new Date(ms).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', hourCycle: 'h23' });
export const staleLine = (ms) => `Last reported at ${clock(ms)}; the server is not answering now.`;

export function renderAbout(main) {
  const settingsSlot = el('div', {}, pendingText('Waiting for the server…'));
  const dataSlot = el('div', {}, pendingText('Waiting for the server…'));
  const logSlot = el('div', {}, pendingText('Loading activity…'));
  main.append(screenHead('About', 'What this server is running, where its data lives, and what it has done recently.'),
    section('What is running', settingsSlot), section('Data', dataSlot),
    section('Recent activity', [el('p', { class: 'help run-log-note', text: RUN_LOG_NOTE }), logSlot]),
    section('Command line', cliView()));
  let drawnAt = 0;
  const tokenNote = (text = TOKEN_NEEDED) => el('p', { class: 'token-needed' }, pendingText(text), ' ',
    el('button', { type: 'button', class: 'link', onclick: () => {
      reopenToken();
      const input = document.querySelector('#auth input');
      if (input) input.focus();
    } }, 'Enter token'));
  const draw = (h) => {
    if (h) {
      settingsSlot.replaceChildren(settingsView(h));
      dataSlot.replaceChildren(dataView(h));
      drawnAt = Date.now();
    } else if (drawnAt) {
      const slot = settingsSlot.querySelector('.stale-slot');
      if (slot) slot.replaceChildren(el('p', { class: 'muted stale-health', text: staleLine(drawnAt) }));
    } else {
      for (const s of [settingsSlot, dataSlot]) s.replaceChildren(needsToken() ? tokenNote() : pendingText(NOT_ANSWERING));
    }
  };
  if (lastHealth() || needsToken()) draw(lastHealth());
  document.addEventListener('health:update', (e) => draw(e.detail));
  const refresh = () => {
    api(`/log?n=${LOG_ROWS}`).then((rows) => logSlot.replaceChildren(activityView(rows)))
      .catch((err) => logSlot.replaceChildren(err && err.status === 401 ? tokenNote(TOKEN_NEEDED_LOG) : errorBox(err.message)));
  };
  return { refresh };
}
