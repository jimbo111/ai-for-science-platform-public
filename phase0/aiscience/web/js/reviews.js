/* Human review of a promoted ledger entry: the Approve / Reject controls and the recorded decision.

   reviewControls(entry, review, { onSaved, mountForm, noteInline }) returns, for an entry whose
   status is 'promoted':
     - with no review: compact 'Approve' and 'Reject' buttons. Either opens a form that restates
       the decision and the claim ('Approve: naproxen > paracetamol (quality)', then 'p … ·
       held-out … · effect …' and FORM_HELP: a review records the decision next to the claim and
       does not change the statistics), then, when the entry's oracle is the placeholder one, the
       warning PLACEHOLDER_NOTE (both buttons stay enabled), with a note (at most 2000 characters) and an optional name (at
       most 80, free text that nothing verifies, as the help under it says), and POSTs
       /ledger/<id>/review {decision, note, reviewer}. The form goes to mountForm(form) when that
       is given (the ledger puts it in a full-width row under the entry; mountForm(null) takes it
       away), else under the buttons. The pressed button carries aria-expanded=true while its
       form is open; pressing it again, Cancel or Escape closes the form (not while a save is in
       flight) and the last two return focus to it. One review form is open at a time on the
       page: opening one closes any other. On success the controls become the review line,
       onSaved(record, entry) is called and the page notice says 'Approval recorded for <claim>.'
       ('Rejection recorded for <claim>.'); on an error the form stays with the message.
     - with a review ({decision, note, reviewer, ts}, as GET /reviews lists it under `latest`):
       the review line, a badge 'approved' / 'rejected' (chip st-approved / st-rejected), a line
       '<name> · <date>' ('no name given' without a name, the date left out when unknown), the note in a details element
       unless noteInline is false (the ledger prints it in the entry's Details panel instead),
       and a 'Change' button that brings back the Approve / Reject controls (a new review is
       recorded; GET /reviews keeps the latest per entry).
   Buttons are named after the claim they review ('Approve: <statement>', 'Change review:
   <statement>'). The sentence REVIEW_NOTE is not repeated per row: the ledger prints it once.
   Any other entry gets null: only promoted claims are reviewed. After a save, focus goes to the
   review line's Change button when it was inside the controls or the form when the save started
   (the submit button is disabled while saving, which drops focus); after Change, to the Approve
   button.

   fetchReviews(opts) is GET /reviews: {latest: {entry_id: record}, awaiting_review: n}. The
   ledger view joins `latest` to its entries by id; /ledger itself carries no review. */
import { api } from './api.js';
import { el, errorBox, toMs, pval, isNum, showNotice } from './dom.js';
import { claimText, signedEffect } from './claims.js';

export const REVIEW_NOTE = 'A review records a human decision. It does not change the statistics.';
export const NOTE_MAX = 2000;
export const REVIEWER_MAX = 80;
export const NAME_HELP = 'Optional. Free text, not verified.';
export const FORM_HELP = 'A review records your decision next to the claim. It does not change the statistics.';
export const NO_NAME = 'no name given';
export const PLACEHOLDER_NOTE = 'Scored by the placeholder oracle (random scores). This claim demonstrates the pipeline; '
  + 'it is not evidence about these candidates.';
const SAVED = { approved: 'Approval recorded for', rejected: 'Rejection recorded for' };

export function fetchReviews(opts = {}) { return api('/reviews', undefined, opts); }

/* The review's local calendar date as YYYY-MM-DD ('' when ts is missing or not a time). */
export function reviewDate(ts) {
  const ms = toMs(ts);
  if (ms == null || !isFinite(ms)) return '';
  const d = new Date(ms);
  if (isNaN(d.getTime())) return '';
  const two = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}`;
}

const decisionOf = (review) => (review && review.decision === 'rejected' ? 'rejected' : 'approved');
const noteOf = (review) => (review && typeof review.note === 'string' ? review.note.trim() : '');
/* '<name> · <date>': 'no name given' when the review has no name, the date left out when unknown. */
export function reviewByline(review) {
  const who = review && typeof review.reviewer === 'string' ? review.reviewer.trim() : '';
  return [who || NO_NAME, reviewDate(review && review.ts)].filter(Boolean).join(' · ');
}

/* The recorded decision: its badge, the byline, the note (unless opts.noteInline is false) and a
   'Change' button when onChange is given (opts.name names the claim for its accessible name). */
export function reviewLine(review, onChange = null, { noteInline = true, name = '' } = {}) {
  const decision = decisionOf(review);
  const note = noteOf(review);
  const by = reviewByline(review);
  return el('div', { class: 'review', tabindex: -1 },
    el('span', { class: `chip st-${decision}`, text: decision }),
    by ? el('p', { class: 'review-by', text: by }) : null,
    noteInline && note ? el('details', {}, el('summary', { text: 'Note' }), el('p', { class: 'prose', text: note })) : null,
    typeof onChange === 'function' ? el('button', { type: 'button', class: 'link change-review',
      'aria-label': name ? `Change review: ${name}` : null, onclick: onChange }, 'Change') : null);
}

const LABEL = {
  approved: { button: 'Approve', submit: 'Record approval' },
  rejected: { button: 'Reject', submit: 'Record rejection' },
};
/* 'p 0.006 · held-out <0.001 · effect +0.24', leaving out what the entry does not have. */
export function numbersLine(entry) {
  const parts = [];
  if (isNum(entry.p)) parts.push(`p ${pval(entry.p)}`);
  if (isNum(entry.holdout_p)) parts.push(`held-out ${pval(entry.holdout_p)}`);
  if (isNum(entry.effect)) parts.push(`effect ${signedEffect(entry.effect)}`);
  return parts.join(' · ');
}

let closeOpenForm = null;       // closes the review form open on the page, if any
let formSeq = 0;

export function reviewControls(entry, review, { onSaved, mountForm, noteInline = true } = {}) {
  if (!entry || entry.status !== 'promoted' || typeof entry.id !== 'string' || !entry.id) return null;
  const box = el('div', { class: 'review-controls' });
  const name = String(entry.statement || entry.id);
  const place = typeof mountForm === 'function' ? mountForm : null;
  const showReviewed = (rec, hadFocus = box.contains(document.activeElement)) => {
    const line = reviewLine(rec, () => {
      box.replaceChildren(...controls());
      const first = box.querySelector('button[data-decision]');
      if (first) first.focus({ preventScroll: true });
    }, { noteInline, name });
    box.replaceChildren(line);
    // keep keyboard focus inside the row, on its Change control
    if (hadFocus) (line.querySelector('button.change-review') || line).focus({ preventScroll: true });
  };
  /* The Approve / Reject buttons and the form slot, built afresh for each (re)review. */
  const controls = () => {
    const formSlot = el('div', { class: 'review-slot' });
    let open = null;            // the decision whose form is showing
    let form = null;
    let busy = false;
    const buttons = {};
    const unmount = () => {
      if (place) place(null); else formSlot.replaceChildren();
      form = null;
    };
    /* Close the form; with refocus, focus goes back to the button that opened it. */
    const close = ({ refocus = false } = {}) => {
      if (busy || !open) return false;
      const was = buttons[open];
      open = null;
      unmount();
      for (const b of Object.values(buttons)) b.setAttribute('aria-expanded', 'false');
      if (closeOpenForm === close) closeOpenForm = null;
      if (refocus && was && was.isConnected) was.focus({ preventScroll: true });
      return true;
    };
    const openForm = (decision) => {
      if (busy) return;
      if (open === decision) { close(); return; }
      if (closeOpenForm && closeOpenForm !== close) closeOpenForm();
      closeOpenForm = close;
      open = decision;
      for (const [d, b] of Object.entries(buttons)) b.setAttribute('aria-expanded', String(d === decision));
      const id = `review-${++formSeq}`;
      const note = el('textarea', { name: 'note', rows: 3, maxlength: NOTE_MAX });
      const reviewer = el('input', { type: 'text', name: 'reviewer', id: `${id}-name`, maxlength: REVIEWER_MAX,
        autocomplete: 'name', 'aria-describedby': `${id}-help` });
      const submit = el('button', { type: 'submit', class: 'primary', text: LABEL[decision].submit });
      const status = el('span', { class: 'status', role: 'status', 'aria-live': 'polite' });
      const errSlot = el('div');
      const nums = numbersLine(entry);
      const placeholder = Boolean(entry.oracle && typeof entry.oracle === 'object' && entry.oracle.kind === 'placeholder');
      form = el('form', { class: 'review-form', 'data-decision': decision, 'aria-label': `${LABEL[decision].button}: ${name}` },
        el('div', { class: 'review-what' },
          el('p', {}, el('b', { text: `${LABEL[decision].button}: ` }), claimText(entry.statement, entry.claim)),
          nums ? el('p', { class: 'review-nums', text: nums }) : null,
          el('p', { class: 'help', text: FORM_HELP })),
        placeholder ? el('div', { class: 'warning warn', role: 'note', text: PLACEHOLDER_NOTE }) : null,
        el('div', { class: 'review-fields' },
          el('label', { class: 'field review-note' }, el('span', { text: 'Note' }), note),
          el('div', { class: 'field review-name' }, el('label', { for: `${id}-name`, text: 'Name' }), reviewer,
            el('p', { class: 'help', id: `${id}-help`, text: NAME_HELP }))),
        el('div', { class: 'form-actions' }, submit,
          el('button', { type: 'button', class: 'link', text: 'Cancel', onclick: () => close({ refocus: true }) }), status),
        errSlot);
      form.addEventListener('keydown', (e) => {
        if (e.key !== 'Escape' || e.isComposing) return;
        e.preventDefault();
        close({ refocus: true });
      });
      form.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (busy) return;
        const hadFocus = box.contains(document.activeElement) || form.contains(document.activeElement);
        busy = true;
        submit.disabled = true;
        errSlot.replaceChildren();
        status.textContent = 'Saving…';
        try {
          const rec = await api(`/ledger/${encodeURIComponent(entry.id)}/review`,
            { decision, note: note.value, reviewer: reviewer.value });
          busy = false;
          open = null;
          if (closeOpenForm === close) closeOpenForm = null;
          unmount();
          showReviewed(rec, hadFocus || document.activeElement === document.body);
          if (typeof onSaved === 'function') onSaved(rec, entry);
          showNotice(`${SAVED[rec && rec.decision ? decisionOf(rec) : decision]} ${claimText(entry.statement, entry.claim)}.`);
        } catch (err) {
          busy = false;
          submit.disabled = false;
          status.textContent = '';
          errSlot.replaceChildren(errorBox(err && err.message ? err.message : String(err)));
        }
      });
      if (place) place(form); else formSlot.replaceChildren(form);
      note.focus();
    };
    for (const decision of ['approved', 'rejected']) {
      buttons[decision] = el('button', { type: 'button', 'data-decision': decision, 'aria-expanded': 'false',
        'aria-label': `${LABEL[decision].button}: ${name}`, onclick: () => openForm(decision) }, LABEL[decision].button);
    }
    return [el('div', { class: 'review-buttons', role: 'group', 'aria-label': 'Review this promoted claim' },
      buttons.approved, buttons.rejected), place ? null : formSlot].filter(Boolean);
  };
  if (review && typeof review === 'object') { showReviewed(review, false); return box; }
  box.append(...controls());
  return box;
}
