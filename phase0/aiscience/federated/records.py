"""Privacy-preserving finding export + a redaction policy.

A `FederatedRecord` is what crosses the trust boundary from a site to the consortium.
The candidate STRUCTURE (the molecule / sequence / vector — a site's crown jewel) is
the sensitive field; the governance signal needed to run the shared frontier (a
content-hash claim id, the within-site-corrected p-value, the score, the accept flag)
leaks almost nothing about *what* was found.

Redaction policy (the privacy ⇄ utility dial, the site's call):
  - PRIVATE (privacy-maximal; the default of FederatedSite.policy and of from_campaign_result):
    hashed claim_id + domain + objective + pvalue + score + accepted. No structure is exported.
    Participates in cumulative FDR and ranking; enables cross-site *dedup* (the same candidate
    string gives the same hash) but not structure-level warm-start. The hash is over the exact
    string: there is no canonicalisation, so two spellings of one molecule ('OCC' / 'CCO', a
    trailing space, NFC / NFD forms) are two claims.
  - SHARED (precompetitive): additionally the candidate identity, so the
    consortium can warm-start real leads across orgs. SHARED is the default of the
    FederatedRecord constructor, of Copilot.federated (share_structure=True) and of
    `cli federated` without --private.

Validation at the boundary (`__post_init__`, so `from_dict` and every constructor path is
covered): policy is exactly PRIVATE or SHARED; a PRIVATE record carries no structure; a
structure is a str and, when a claim_id is also given, must hash to it (under the current
AISCI_FED_SECRET); score is a finite real number; accepted is a real bool. Each violation
raises ValueError. What this cannot check: site identity is unauthenticated in this in-process
shape. A PRIVATE record (no structure) that carries an existing claim_id cannot be verified
against anything, so it still adds evidence to that claim and can set its `accepted` flag (the
frontier only refuses it when its domain/objective differ from the claim's). Binding a record
to a site needs signed transport (deployment work).

Threat model: the claim_id is a content hash, not a private-set-intersection protocol.
Because `domain` and `objective` travel in the clear in the same record, anyone who can
compute the hash and enumerate the candidate space can dictionary-attack it and recover the
structure. So PRIVATE protects structure only when either the candidate space is high-entropy
(not enumerable) or the attacker lacks the consortium HMAC secret (see below). It does not
hide structure on an enumerable space from a consortium member who holds the secret; that
needs real PSI or a salted commit-reveal, which is not implemented.

Optional hardening (`AISCI_FED_SECRET`): when a per-consortium secret is set, the claim_id is
an HMAC keyed by it, so a party without the secret (an external aggregator, a wire observer, a
non-member site) cannot reproduce — hence cannot dictionary-attack — the id, while members who
share the secret still dedup the same candidate to the same id. The secret is never stored on
the record or serialized across the boundary; a durable frontier file stores only a short HMAC
fingerprint of it (`_secret_fingerprint`), so a resume under a different, added or removed
secret is refused instead of re-counting the same measurement. A set-but-blank value is an
error, not "no secret". stdlib only — keyless.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import numbers
import os
from dataclasses import asdict, dataclass


class RedactionPolicy:
    PRIVATE = "private"      # no structure crosses the boundary
    SHARED = "shared"        # the candidate identity is shared too


def _consortium_secret() -> bytes | None:
    """The optional per-consortium HMAC key (AISCI_FED_SECRET), or None when the variable is unset.
    Keys the claim_id and the frontier's persisted (claim, site) dedup tokens — never stored or
    transported. All sites in a consortium set the SAME value so dedup still works. A set but blank
    value raises ValueError: silently treating it as 'no secret' would change every claim_id."""
    s = os.environ.get("AISCI_FED_SECRET")
    if s is None:
        return None
    if s.strip() == "":
        raise ValueError("AISCI_FED_SECRET is set but empty; unset it or give it a value")
    return s.encode("utf-8")


def _secret_fingerprint(secret: bytes | None) -> str:
    """A short, non-reversible tag of the consortium key ('none' without one), stored in a frontier
    file so a resume under a different key is detected: the key changes every claim_id and dedup
    token, so the same measurement would otherwise count as new corroboration."""
    if secret is None:
        return "none"
    return hmac.new(secret, b"aisci-fed-keycheck", hashlib.sha256).hexdigest()[:16]


def _check_policy(policy) -> None:
    if policy not in (RedactionPolicy.PRIVATE, RedactionPolicy.SHARED):
        raise ValueError(f"unknown redaction policy {policy!r}; choose "
                         f"{RedactionPolicy.PRIVATE!r} or {RedactionPolicy.SHARED!r}")


def _is_real(x) -> bool:
    """A real number that is not a bool and not a numeric string."""
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _claim_id(domain: str, objective: str, candidate: str, *, secret: bytes | None = None) -> str:
    # Delimiter-safe canonical hash: a raw 'a|b|c' join would let two distinct (domain, objective,
    # candidate) tuples collide whenever a field contained '|'. The claim_id is the FDR-family key
    # and the cross-site dedup key, so a collision undercounts the BH denominator and loosens
    # cumulative-FDR control; the fields are therefore JSON-encoded before hashing.
    # When a consortium secret is set, HMAC-key the digest so a non-member can't reproduce the id
    # (raises the dictionary-attack bar against parties without the secret).
    blob = json.dumps([domain, objective, candidate]).encode("utf-8")
    digest = hmac.new(secret, blob, hashlib.sha256).hexdigest() if secret \
        else hashlib.sha256(blob).hexdigest()
    return "claim:" + digest[:16]


def _safe_pvalue(p) -> float:
    """Coerce a p-value crossing the trust boundary into (0, 1]. `float(p)` runs first, so a value
    float() cannot parse raises (None or a list -> TypeError, 'abc' -> ValueError), a numeric string
    such as '0.01' is accepted as 0.01 and True becomes 1.0. A number outside (0, 1] or non-finite
    (a buggy/hostile site sending p<=0, p>1, NaN) maps to 1.0 ('no evidence'), so a malformed p can
    never manufacture a promotion downstream."""
    p = float(p)
    return p if (math.isfinite(p) and 0.0 < p <= 1.0) else 1.0


@dataclass
class FederatedRecord:
    site: str
    domain: str
    objective: str
    pvalue: float
    candidate: str | None = None              # None when redacted to PRIVATE
    score: float = 0.0
    accepted: bool = False
    claim_id: str = ""                         # content hash; survives redaction
    policy: str = RedactionPolicy.SHARED       # what level this record was emitted at

    # ENFORCED here, for every way a record is built (by hand, redacted(), from_dict,
    # from_campaign_result): the policy is a known label, PRIVATE ⇒ no structure (the constructor
    # never strips silently — emit through redacted() to drop it), a structure matches its
    # claim_id, and score/accepted have the types the frontier merges on. ValueError otherwise.
    def __post_init__(self):
        _check_policy(self.policy)
        if self.candidate is not None and not isinstance(self.candidate, str):
            raise ValueError(f"FederatedRecord candidate must be a str or None; "
                             f"got {type(self.candidate).__name__}")
        if self.policy == RedactionPolicy.PRIVATE and self.candidate is not None:
            raise ValueError("a PRIVATE FederatedRecord must not carry a candidate structure; "
                             "emit it with redacted(RedactionPolicy.PRIVATE) to drop it")
        if not isinstance(self.claim_id, str):
            raise ValueError(f"FederatedRecord claim_id must be a str; got {self.claim_id!r}")
        if self.candidate is not None:
            expected = _claim_id(self.domain, self.objective, self.candidate,
                                 secret=_consortium_secret())
            if not self.claim_id:
                self.claim_id = expected
            elif self.claim_id != expected:
                # a structure travelling under another claim's id would take that claim's
                # attribution, seed warm_start with its own structure and rewrite its domain
                raise ValueError(
                    f"FederatedRecord claim_id {self.claim_id!r} does not match its candidate "
                    f"(domain, objective, candidate) under the current AISCI_FED_SECRET: it was "
                    f"hashed under a different consortium key, or it carries another claim's id")
        elif not self.claim_id:
            raise ValueError("FederatedRecord needs a candidate or an explicit claim_id")
        if not _is_real(self.score) or not math.isfinite(float(self.score)):
            raise ValueError(f"FederatedRecord score must be a finite real number; "
                             f"got {self.score!r}")
        self.score = float(self.score)
        if not isinstance(self.accepted, bool):          # 'False' is truthy
            raise ValueError(f"FederatedRecord accepted must be True or False; "
                             f"got {self.accepted!r}")
        self.pvalue = _safe_pvalue(self.pvalue)         # fail-safe at the trust boundary

    def redacted(self, policy: str) -> "FederatedRecord":
        """Return a copy emitted at `policy` — PRIVATE drops the structure (claim_id kept).
        An unknown policy raises ValueError (a typo must not become a new label)."""
        _check_policy(policy)
        keep_structure = policy == RedactionPolicy.SHARED
        return FederatedRecord(
            site=self.site, domain=self.domain, objective=self.objective, pvalue=self.pvalue,
            candidate=self.candidate if keep_structure else None,
            score=self.score, accepted=self.accepted, claim_id=self.claim_id, policy=policy)

    # ---- transport / persistence ----
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FederatedRecord":
        return cls(**d)

    @classmethod
    def from_campaign_result(cls, result, *, site: str,
                             policy: str = RedactionPolicy.PRIVATE) -> "FederatedRecord":
        """Build a record from a Phase-2 CampaignResult, redacted to `policy` (PRIVATE default)."""
        d = result.discovery
        full = cls(site=site, domain=result.domain, objective=result.objective,
                   candidate=d.best, pvalue=d.stat_gate.get("p_bonferroni", 1.0),
                   score=round(d.estimate.mean, 4), accepted=bool(result.accepted))
        return full.redacted(policy)
