/* Renders a ledger claim from the structured `claim` object the API sends with each row
   ({arms, controls, objective, domain, replicates, arm_labels, control_labels}); a row without
   one (a free-text statement, or a caller that passes only the statement) renders as plain text.
   Statements are never parsed: free text that happens to contain ' > ', ' on ' and ' in ' stays
   whole.

   A chemistry claim carries arm_labels / control_labels: the library name of each SMILES,
   position by position (null for a molecule without one). A named molecule shows its name with
   the SMILES after it in a muted code element; a side with no names at all renders as before,
   its candidates joined by ' + ' in one code element. The objective chip carries an up arrow:
   every objective the loop optimises is maximised (Domain.objective_info: higher_is_better). */
import { el, chip, isNum } from './dom.js';

const names = (xs) => (Array.isArray(xs) ? xs.map(String).join(' + ') : '');
const label = (labels, i) => (Array.isArray(labels) && typeof labels[i] === 'string' && labels[i] ? labels[i] : null);
/* One side of a claim (arms or controls). */
function side(xs, labels) {
  const list = Array.isArray(xs) ? xs.map(String) : [];
  if (!list.some((_, i) => label(labels, i))) return el('code', { text: names(xs) });
  const parts = [];
  list.forEach((smiles, i) => {
    if (i) parts.push(' + ');
    const name = label(labels, i);
    parts.push(name ? el('span', { class: 'mol' }, el('span', { class: 'mol-name', text: name }), ' ', el('code', { class: 'muted', text: smiles }))
      : el('code', { text: smiles }));
  });
  return el('span', { class: 'claim-side' }, parts);
}
export function claimCell(statement, claim = null) {
  const arms = claim && names(claim.arms);
  const controls = claim && names(claim.controls);
  if (!arms || !controls) return el('span', { text: statement == null ? '' : String(statement) });
  const reps = claim.replicates;
  return el('span', { class: 'claim' }, side(claim.arms, claim.arm_labels), el('span', { class: 'gt', text: '>' }),
    side(claim.controls, claim.control_labels),
    claim.objective ? el('span', { class: 'chip chip-muted', title: 'higher is better' }, `${claim.objective} ↑`) : null,
    typeof reps === 'number' ? chip(`replicates=${reps}`, 'chip-muted') : null);
}
/* An effect (difference of mean scores, arm minus control, on the objective's 0-1 score) with its
   sign: '+0.16', '-0.80', '—' when missing. A value that rounds to zero carries no sign ('0.00'). */
export function signedEffect(x) {
  if (!isNum(x)) return '—';
  const shown = Math.abs(x).toFixed(2);
  if (Number(shown) === 0) return '0.00';
  return `${x > 0 ? '+' : '-'}${shown}`;
}
/* A muted chip when the data points the other way: a negative effect with a one-sided p above 0.95
   (the arm scored lower than the control). Null otherwise. Takes a row with `effect` and `p`. */
export function oppositeChip(row) {
  if (!row || !isNum(row.effect) || !isNum(row.p) || !(row.effect < 0 && row.p > 0.95)) return null;
  return chip('opposite direction observed', 'chip-muted');
}
