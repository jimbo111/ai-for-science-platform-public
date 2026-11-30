/* Human review of a promoted ledger entry: the Approve / Reject controls and the recorded decision.

   reviewControls(entry, review, { onSaved }) returns, for an entry whose status is 'promoted':
     - with no review: 'Approve' and 'Reject' buttons; either opens an inline form (a note, at most
       2000 characters, and an optional reviewer name, at most 80) that POSTs
       /ledger/<id>/review {decision, note, reviewer}. On success the controls become the review
       line and onSaved(record, entry) is called; on an error the form stays with the message.
     - with a review ({decision, note, reviewer, ts}, as GET /reviews lists it under `latest`):
       the line 'approved by <name> on <date>' (or 'rejected …'; 'by <name>' is left out when no
       name was given), with the note in a details element, and a 'Change review' button that
       brings back the Approve / Reject controls (a new review is recorded; GET /reviews keeps
       the latest per entry).
   Buttons are named after the claim they review ('Approve: <statement>'). The sentence
   REVIEW_NOTE is not repeated per row: the ledger prints it once. Any other entry gets null:
   only promoted claims are reviewed. The reviewer name is free text that nothing verifies, and
   the form says so. After a save, focus goes to the review line when it was inside the controls
   when the save started (the submit button is disabled while saving, which drops focus).

   fetchReviews(opts) is GET /reviews: {latest: {entry_id: record}, awaiting_review: n}. The
   ledger view joins `latest` to its entries by id; /ledger itself carries no review. */
import { api } from './api.js';
import { el, errorBox, toMs } from './dom.js';

export const REVIEW_NOTE = 'A review records a human decision. It does not change the statistics.';
export const NOTE_MAX = 2000;
export const REVIEWER_MAX = 80;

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

/* 'approved by Ada on 2026-01-01'; 'by …' and 'on …' are left out when unknown. */
export function reviewText(review) {
  const decision = review && review.decision === 'rejected' ? 'rejected' : 'approved';
  const who = review && typeof review.reviewer === 'string' ? review.reviewer.trim() : '';
  const date = reviewDate(review && review.ts);
  return decision + (who ? ` by ${who}` : '') + (date ? ` on ${date}` : '');
}

/* The recorded decision, with its note (if any) in a details element. */
export function reviewLine(review, onChange = null) {
  const note = review && typeof review.note === 'string' ? review.note.trim() : '';
  const kind = review && review.decision === 'rejected' ? 'chip-danger' : 'chip-ok';
  return el('div', { class: 'review', tabindex: -1 },
    el('p', {}, el('span', { class: `chip ${kind}`, text: reviewText(review) })),
    note && el('details', {}, el('summary', { text: 'Note' }), el('p', { class: 'prose', text: note })),
    typeof onChange === 'function' ? el('button', { type: 'button', class: 'link change-review', onclick: onChange }, 'Change review') : null);
}

const LABEL = {
  approved: { button: 'Approve', submit: 'Record approval' },
  rejected: { button: 'Reject', submit: 'Record rejection' },
};

export function reviewControls(entry, review, { onSaved } = {}) {
  if (!entry || entry.status !== 'promoted' || typeof entry.id !== 'string' || !entry.id) return null;
  const box = el('div', { class: 'review-controls stack' });
  const name = String(entry.statement || entry.id);
  const showReviewed = (rec, hadFocus = box.contains(document.activeElement)) => {
    const line = reviewLine(rec, () => {
      box.replaceChildren(...controls());
      const first = box.querySelector('button[data-decision]');
      if (first) first.focus({ preventScroll: true });
    });
    box.replaceChildren(line);
    if (hadFocus) line.focus({ preventScroll: true });        // keep keyboard focus inside the row
  };
  /* The Approve / Reject buttons and the form slot, built afresh for each (re)review. */
  const controls = () => {
    const formSlot = el('div');
    let open = null;            // the decision whose form is showing
    let busy = false;
    const buttons = {};
    const close = () => {
      if (busy) return;                                         // a request in flight still lands
      open = null;
      formSlot.replaceChildren();
      for (const b of Object.values(buttons)) b.setAttribute('aria-expanded', 'false');
    };
    const openForm = (decision) => {
      if (busy) return;
      if (open === decision) { close(); return; }
      open = decision;
      for (const [d, b] of Object.entries(buttons)) b.setAttribute('aria-expanded', String(d === decision));
      const note = el('textarea', { name: 'note', rows: 3, maxlength: NOTE_MAX });
      const reviewer = el('input', { type: 'text', name: 'reviewer', maxlength: REVIEWER_MAX, autocomplete: 'name' });
      const submit = el('button', { type: 'submit', class: 'primary', text: LABEL[decision].submit });
      const status = el('span', { class: 'status', role: 'status', 'aria-live': 'polite' });
      const errSlot = el('div');
      const form = el('form', { class: 'stack', 'data-decision': decision },
        el('label', { class: 'field' }, el('span', { text: 'Note' }), note),
        el('label', { class: 'field' }, el('span', { text: 'Your name (optional; free text, not verified)' }), reviewer),
        el('div', { class: 'form-actions' }, submit,
          el('button', { type: 'button', class: 'link', text: 'Cancel', onclick: close }), status),
        errSlot);
      form.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (busy) return;
        const hadFocus = box.contains(document.activeElement);   // before disabling the button drops it
        busy = true;
        submit.disabled = true;
        errSlot.replaceChildren();
        status.textContent = 'Saving…';
        try {
          const rec = await api(`/ledger/${encodeURIComponent(entry.id)}/review`,
            { decision, note: note.value, reviewer: reviewer.value });
          busy = false;
          showReviewed(rec, hadFocus || document.activeElement === document.body);
          if (typeof onSaved === 'function') onSaved(rec, entry);
        } catch (err) {
          busy = false;
          submit.disabled = false;
          status.textContent = '';
          errSlot.replaceChildren(errorBox(err && err.message ? err.message : String(err)));
        }
      });
      formSlot.replaceChildren(form);
      note.focus();
    };
    for (const decision of ['approved', 'rejected']) {
      buttons[decision] = el('button', { type: 'button', 'data-decision': decision, 'aria-expanded': 'false',
        'aria-label': `${LABEL[decision].button}: ${name}`, onclick: () => openForm(decision) }, LABEL[decision].button);
    }
    return [el('div', { class: 'row', role: 'group', 'aria-label': 'Review this promoted claim' },
      buttons.approved, buttons.rejected), formSlot];
  };
  if (review && typeof review === 'object') { showReviewed(review, false); return box; }
  box.append(...controls());
  return box;
}
