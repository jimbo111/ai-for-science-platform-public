"""The federated frontier coordinator — the consortium's shared discovery surface.

It receives `FederatedRecord`s from N sites and:
  1. Merges them, deduping by content-hash claim_id, so the same finding discovered
     at two sites is one corroborated hypothesis (best score, any opt-in shared
     structure; snapshot mode combines the sites' p-values inside the ledger, with Fisher's
     method (dependence='independent') or per-claim Bonferroni (dependence='arbitrary');
     online mode tests the first report only), tracking which sites
     contributed at which trust boundary. Only a new (claim, site) pair adds evidence: a
     same-site re-send changes nothing except revealing a structure it had kept PRIVATE.
  2. Gates promotion on cumulative FDR. Every tested winner (accepted or not) is submitted,
     so the null p-values stay ~Uniform. (Gating the family by `accepted` first would
     truncate the nulls to p<alpha and make BH a no-op.)
       - snapshot (online=False, default): each claim enters the `CumulativeFDRLedger`
         with the combined p of every distinct site that reported it (Fisher (independent)
         or Bonferroni R x min p (arbitrary)), and Benjamini-Hochberg (or BY under
         'arbitrary') runs over the whole pooled family (the deferred A2
         item). Revocable: a promotion can be withdrawn as the family grows.
       - online (online=True): each claim is tested once by LORD++, on its first report;
         later sites are recorded display-only (corroboration(), reporting_sites()) and
         never combined. Irrevocable.
     The FDR guarantee is for the ledger's rejection set. `accepted` (within-site
     significance + reproduction + safety) is then applied as a post-ledger,
     non-statistical filter (promotion = ledger-reject and accepted), and that announced
     subset has no general FDR guarantee of its own: a filter that withholds true effects
     and keeps nulls can raise its false share far above q (2,000 trials, q=0.05: 50 true
     effects withheld, 50 accepted nulls -> BH set FDR 0.025, announced set 0.72). The
     shipped site gate is meant to drop mostly nulls, but nothing here bounds it.
  3. Exposes a federated warm start: promoted findings whose sites opted into SHARED
     structure seed a joining site's next run (cross-org compounding), while PRIVATE
     findings contribute governance signal without ever revealing a structure.

A shared-frontier promotion is still *pending consortium human review* and is never
auto-accepted (A1 stands: federation pools in-silico evidence under joint FDR; it
doesn't make it real). JSON-persistable: `save` writes atomically and records a fingerprint
of AISCI_FED_SECRET; `load` validates the file (ledger state, online clock, corroboration)
and raises ValueError naming the file for anything malformed or impossible. stdlib only — keyless.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import replace

from ._persist import atomic_write_json
from .ledger import CumulativeFDRLedger, _check_level, _is_real
from .online_fdr import OnlineFDRLedger
from .records import (
    FederatedRecord,
    RedactionPolicy,
    _consortium_secret,
    _secret_fingerprint,
)


def _dedup_token(cid: str, site: str, secret: bytes | None) -> str:
    """A persist-safe (claim, site) dedup-membership token. HMAC-keyed by the consortium secret when
    set, so a file-holder WITHOUT the secret can't link a PRIVATE site to a revealed structure via the
    durability file; the plaintext pair otherwise (no secret -> the file still contains the linkage,
    the same caveat as the claim_id). Even keyed, a member holding the secret recovers the linkage by
    trying the few site names, so this hides it only from parties without the secret."""
    blob = f"{cid}\x1f{site}".encode("utf-8")
    return hmac.new(secret, blob, hashlib.sha256).hexdigest()[:16] if secret else f"{cid}\x1f{site}"


class FederatedFrontier:
    def __init__(self, q: float = 0.05, dependence: str = "independent", online: bool = False):
        # online=True uses LORD++ — each promotion is IRREVOCABLE (safe to announce to a human),
        # at the cost of order-dependence; online=False (default) is the snapshot BH view which is
        # re-computable but revocable. Both control FDR at level q/alpha for the LEDGER's rejection
        # set (online: independent p-values only); promoted_records() further keeps only accepted
        # claims, a subset with no guarantee of its own (module docstring). Whitelist dependence
        # values so a typo (e.g. 'arbatrary', 'positive') isn't silently treated as 'independent'
        # (a weaker-than-intended guarantee).
        _check_level("q", q)                             # a real number in (0,1)
        if dependence not in ("independent", "arbitrary"):
            raise ValueError(
                f"unknown dependence={dependence!r}; choose 'independent' or 'arbitrary' (BY).")
        # The online rule here is LORD++, which is claimed to control FDR for independent p-values
        # only (no PRDS result is cited or checked in this repository). Dependence-robust online
        # rules exist (LOND with dependence-adjusted levels, e-LOND) but none is implemented here,
        # so refuse rather than silently drop a requested 'arbitrary'-dependence guarantee.
        if online and dependence == "arbitrary":
            raise ValueError(
                "dependence='arbitrary' is not supported with online=True: the online rule here is "
                "LORD++, which controls FDR for independent p-values only, and no dependence-robust "
                "online rule (e.g. LOND, e-LOND) is implemented. Use online=False for "
                "Benjamini-Yekutieli.")
        self.q = q
        self.dependence = dependence
        self.online = online
        self.ledger = OnlineFDRLedger(alpha=q) if online else CumulativeFDRLedger(q=q, dependence=dependence)
        self.records: dict[str, FederatedRecord] = {}        # claim_id -> merged record
        self._sites: dict[str, dict] = {}                    # claim_id -> {site: policy} (attribution)
        self._counted: set[str] = set()                      # (claim,site) dedup tokens (persist-safe)
        self._stream_claim: dict[str, str] = {}              # legacy online files: stream_id -> claim_id
        # base claims of the legacy stream keys, built once by load() so the online ingest path is
        # O(1) per record. Only valid while nothing writes _stream_claim after load (ingest does not).
        self._legacy_tested: set[str] = set()
        self._corrob: dict[str, dict] = {}                   # online: claim_id -> {n_sites, best_p} (display)
        # caller-owned JSON-safe metadata persisted with the ledger (e.g. Copilot.federated stamps
        # the site partition of each domain/objective here so a re-partitioned resume is refused)
        self.meta: dict = {}

    def ingest(self, record: FederatedRecord) -> None:
        cid = record.claim_id
        cur = self.records.get(cid)
        # A claim_id names one (domain, objective, candidate). A SHARED record's id is checked
        # against its structure at construction; a PRIVATE one cannot be, so at least refuse one
        # that names an existing claim under another domain/objective, before any state changes.
        if cur is not None and (cur.domain, cur.objective) != (record.domain, record.objective):
            raise ValueError(
                f"record from site {record.site!r} names claim {cid!r} under "
                f"domain/objective {record.domain!r}/{record.objective!r}, but that claim is "
                f"{cur.domain!r}/{cur.objective!r}")
        sites = self._sites.setdefault(cid, {})
        # Dedup on a stable, persist-safe token, not `_sites` membership: the persisted attribution is
        # REDACTED for revealed claims (a PRIVATE contributor is dropped from the saved `_sites`), so a
        # `_sites`-based new_site check would RE-count that site on resume -> double-count -> Type-I
        # inflation. `_counted` is persisted in full (as opaque tokens), so resume dedup stays exact.
        tok = _dedup_token(cid, record.site, _consortium_secret())
        new_site = tok not in self._counted              # first time THIS site reports THIS claim
        if not new_site and cur is not None:
            # A re-send of a (claim, site) pair already counted (a retry, or a re-ingest after
            # load) is the same measurement: it never changes the ledger, accepted, score or an
            # existing SHARED policy — otherwise the announced frontier would pair the tested p of
            # the first report with the acceptance of an untested later one. The one permitted
            # effect is the site revealing a structure it had kept PRIVATE.
            if cur.candidate is None and record.candidate is not None:
                self.records[cid] = replace(cur, site=record.site, candidate=record.candidate,
                                            policy=RedactionPolicy.SHARED)
                sites[record.site] = RedactionPolicy.SHARED
            return
        self._counted.add(tok)
        sites[record.site] = record.policy
        if cur is None:
            self.records[cid] = record
        else:
            # merge a new site's corroborating record: best score, reveal structure if any site
            # shared it, asserted if any site accepted it. The authoritative family p lives in the
            # ledger. (A same-site re-send never reaches this merge; see above.)
            # `is not None`, not truthiness: an empty-string structure is still a structure
            cand = cur.candidate if cur.candidate is not None else record.candidate
            # When the structure is revealed by the INCOMING record (a SHARED site publishing what a
            # PRIVATE site reported first), the merged record must be attributed to the SHARER —
            # keeping cur.site stamped a PRIVATE site's name onto a now-revealed structure in both
            # promoted_records() and the durability file, the exact linkage _redacted_sites exists
            # to prevent (and it was ingest-order dependent: SHARED-first was safe).
            site = record.site if (cur.candidate is None and record.candidate is not None) else cur.site
            self.records[cid] = replace(
                cur, site=site, score=max(cur.score, record.score), candidate=cand,
                accepted=cur.accepted or record.accepted,
                policy=RedactionPolicy.SHARED if cand is not None else cur.policy)
        # Every tested winner enters the family (valid-null requirement); the snapshot
        # ledger combines corroborating submissions with Fisher's method (independent) or per-claim
        # Bonferroni (arbitrary). Corroborate only on a new (claim, site) pair: a network retry or a
        # load-then-reingest on resume is the same measurement, not independent corroboration.
        # Fisher's method is not conservative, so counting it again would shrink the family p on
        # duplicated evidence (Fisher(0.01, 0.01) = 1.02e-3) and inflate the Type-I error.
        if new_site:
            if self.online:
                # Online, each claim is tested through LORD++ exactly once, on its first submission.
                # An earlier design tested each (claim, site) pair as a separate stream hypothesis and
                # promoted a claim when any per-site test rejected. That gives every claim several
                # promotion chances while LORD++ controls FDR only over the per-site stream tests:
                # corroboration collapses many true stream rejections into few true claims while
                # false rejections stay singletons, so claim-level FDR, the rate that matters because
                # a promotion is announced once and not withdrawn, then exceeds alpha.
                # tests/test_federated_pins.py measures the one-test-per-claim design (mean FDP 0.054
                # at q=0.10 over 2,000 trials in its setting, asserted <= q). Nothing in the
                # repository measures the union design; a one-off re-implementation, not kept, gave
                # claim-level FDR 0.14-0.28 for it, depending on the mix.
                # Later corroborating evidence is recorded below (n_sites, best p) and exposed for
                # display through corroboration(), reporting_sites() and stats()['corroboration']. It
                # is not FDR-tested and cannot re-open an irrevocable online decision, so whatever
                # shows it to a human must label it display-only. (A claim-level-correct online
                # corroboration rule needs e-process merging, which is not implemented.) The ledger is
                # keyed by the plain claim_id with no site metadata, so the persisted ledger does not
                # carry the (claim, site) linkage the redaction layer removes everywhere else.
                if cid not in self.ledger.claims and cid not in self._legacy_tested:
                    self.ledger.submit(cid, record.pvalue, domain=record.domain,
                                       objective=record.objective)
                else:
                    # Seed n_sites and best_p from the first (ledger-tested) site so both range over
                    # the same set — all sites reporting the claim — not n_sites counting the first
                    # site while best_p (min) silently excludes its p.
                    e = self._corrob.get(cid)
                    if e is None:
                        e = self._corrob.setdefault(
                            cid, {"n_sites": 1, "best_p": self._display_p(cid)})
                    e["n_sites"] += 1
                    e["best_p"] = min(e["best_p"], record.pvalue)
            else:
                self.ledger.submit(cid, record.pvalue, domain=record.domain, objective=record.objective)

    def _redacted_sites(self, cid: str) -> dict:
        """The `sites` attribution map to persist: once REVEALED (a SHARED peer published the
        structure), only SHARED contributors are listed — a PRIVATE site that also found it is
        dropped from this map, as `contributing_sites` does at query time. This redacts
        the map only, not the file: the `counted` dedup tokens saved beside it still link that site
        to the claim (plaintext 'claim\x1fsite' without AISCI_FED_SECRET; with a secret any member
        can recover the link by trying the few site names), and the ledger's `count` shows how
        many sites reported it. A frontier file is consortium-internal, not a redacted export."""
        sites = self._sites.get(cid, {})
        rec = self.records.get(cid)
        if rec is not None and rec.candidate is not None:
            return {s: pol for s, pol in sites.items() if pol == RedactionPolicy.SHARED}
        return dict(sites)

    def contributing_sites(self, claim_id: str) -> set | None:
        """Sites linked to a claim. Once a structure is REVEALED (a SHARED peer published it),
        only the SHARED contributors are attributable — a PRIVATE site that also found it is
        not exposed as having worked on the now-public structure."""
        sites = self._sites.get(claim_id)
        if sites is None:
            return None
        rec = self.records.get(claim_id)
        if rec is not None and rec.candidate is not None:
            return {s for s, pol in sites.items() if pol == RedactionPolicy.SHARED}
        return set(sites)

    def _tested_claims(self) -> set:
        """Claims already tested by the online ledger: plain claim_id keys (current format) plus the
        base claims of legacy per-site stream keys (older save files). Builds two sets, so
        ingest() does not call it (it checks ledger.claims and _legacy_tested directly)."""
        return set(self._stream_claim.values()) | {k for k in self.ledger.claims if k in self.records}

    def _promoted_claim_ids(self) -> set:
        """Promoted base claim_ids for either ledger. Current online format keys by claim_id directly;
        legacy online files keyed streams by (claim, site), so map those back to their claim."""
        prom = self.ledger.promoted()
        if self.online:
            return {self._stream_claim.get(sid, sid) for sid in prom}
        return prom

    def _display_p(self, cid: str) -> float:
        """The decision-relevant p to display for a promoted claim. Snapshot: the combined family p.
        Online: the p the irrevocable decision was made on (legacy files: min over per-site streams)."""
        if not self.online:
            return self.ledger.claims[cid]["pvalue"]
        e = self.ledger.claims.get(cid)
        if e is not None:
            return e["pvalue"]
        ps = [self.ledger.claims[sid]["pvalue"] for sid, c in self._stream_claim.items()
              if c == cid and sid in self.ledger.claims]
        return min(ps) if ps else float("nan")

    def corroboration(self, claim_id: str) -> dict | None:
        """Online: display-only corroboration evidence for a claim — how many sites reported it and
        the best p across them (the first, tested report included). NOT FDR-tested (the online
        decision is one-shot), so it never changes a promotion; None when only one site reported
        the claim (or in snapshot mode). Kept so later evidence is not dropped."""
        e = self._corrob.get(claim_id)
        return {"n_sites": e["n_sites"], "best_p": e["best_p"]} if e else None

    def reporting_sites(self, claim_id: str) -> int:
        """How many distinct site reports stand behind a claim (a count, never names, so the
        redaction is unchanged; contributing_sites() drops PRIVATE contributors of a revealed claim,
        this does not). Snapshot: the ledger's `count`, the number of p-values combined (Fisher
        (independent) or Bonferroni (arbitrary)).
        Online: 1 plus the later display-only corroborating reports (`corroboration()['n_sites']`);
        only the first was FDR-tested. 0 for an unknown claim. A same-site re-send never counts."""
        if claim_id not in self.records:
            return 0
        if not self.online:
            e = self.ledger.claims.get(claim_id)
            return int(e["count"]) if e is not None else 0
        e = self._corrob.get(claim_id)
        return int(e["n_sites"]) if e else 1

    def promoted_records(self) -> list[FederatedRecord]:
        """The shared frontier: claims the ledger rejects (BH / LORD++) AND that a site accepted.
        Deterministic order. The record's pvalue is the decision-relevant p: snapshot, the ledger's
        combined family p over all reporting sites (Fisher (independent) or Bonferroni
        (arbitrary)); online, the p of the claim's FIRST report,
        the only one LORD++ tested (later reports are display-only, see corroboration()). The FDR
        guarantee is for the ledger's rejection set; this accepted subset has none of its own (see
        the module docstring)."""
        out = []
        for cid in sorted(self._promoted_claim_ids()):        # sorted -> hash-seed independent
            rec = self.records.get(cid)
            if rec is None or not rec.accepted:               # post-BH, non-statistical filter
                continue
            out.append(replace(rec, pvalue=self._display_p(cid)))
        return out

    def warm_start(self, domain: str, objective: str, k: int = 8) -> list[str]:
        """Cross-org compounding: promoted, structure-shared leads for (domain, objective),
        ranked by score (ties broken by claim_id for determinism). PRIVATE-only findings are
        excluded — there is no structure to seed."""
        hits = [r for r in self.promoted_records()
                if r.domain == domain and r.objective == objective and r.candidate is not None]
        hits.sort(key=lambda r: (-r.score, r.claim_id))
        return [r.candidate for r in hits[:k]]

    def stats(self) -> dict:
        v = self.ledger.verdict()
        # `promoted` is the ACTUAL shared frontier (BH-reject and accepted), the number the CLI
        # and audit log report — not the ledger's raw BH-reject count, which would overstate it
        # (and even count a safety-withheld finding as promoted). `bh_rejected` keeps the raw
        # FDR-procedure count visible for transparency.
        out = {"claims": len(self.records), "family": v["n"],
               "promoted": len(self.promoted_records()), "bh_rejected": v["n_promoted"],
               "sites": sorted({s for ss in self._sites.values() for s in ss}),
               "fdr": v}
        if self._corrob:                                 # online: display-only corroboration evidence
            out["corroboration"] = {c: dict(e) for c, e in sorted(self._corrob.items())}
        return out

    # ---- durability ----
    def save(self, path) -> None:
        """Write the frontier atomically (the previous file survives any failure). The ledger state
        is the ledger's own `to_dict` with site metadata stripped; online files also carry the clock
        (t, rejections, w0) under "online_state". `key_check` fingerprints AISCI_FED_SECRET, and
        `meta` (only when non-empty) carries the caller's metadata."""
        data = {
            "q": self.q, "dependence": self.dependence, "online": self.online,
            # which consortium key wrote the claim_ids and dedup tokens (never the key itself)
            "key_check": _secret_fingerprint(_consortium_secret()),
            "records": {c: r.to_dict() for c, r in self.records.items()},
            # Drop PRIVATE contributors of revealed claims from the attribution map (see
            # _redacted_sites), and persist the dedup membership separately as tokens so resume
            # stays exact. The tokens are not opaque without AISCI_FED_SECRET (plaintext
            # 'claim\x1fsite', so a redacted private contributor's name is in the file) and are
            # guessable by any member with it; see _dedup_token.
            "sites": {c: self._redacted_sites(c) for c in self._sites},
            "counted": sorted(self._counted),
            # Strip any `site`/`base_claim` meta before the ledger hits disk: current online entries
            # are keyed by plain claim_id and carry no site, but a ledger resumed from a LEGACY file
            # still holds per-site stream entries whose meta linked a (possibly PRIVATE) site to a
            # claim in plaintext — don't re-persist that linkage. (Legacy stream KEYS
            # `cid#site` are kept verbatim: rewriting them would break the promoted-stream mapping,
            # and the legacy file already exposed them.)
            "ledger_claims": {k: {kk: vv for kk, vv in e.items() if kk not in ("site", "base_claim")}
                              for k, e in self.ledger.claims.items()},
        }
        if self.meta:                                    # caller metadata (omitted when empty)
            data["meta"] = self.meta
        if self.online:                                  # the online ledger needs its clock too
            data["online_state"] = {"t": self.ledger.t, "rejections": self.ledger.rejections,
                                    "w0": self.ledger.w0}
            if self._stream_claim:                       # legacy stream_id -> claim_id map
                data["stream_claim"] = self._stream_claim
            if self._corrob:                             # display-only corroboration evidence
                data["corroboration"] = self._corrob
        atomic_write_json(path, data)

    @classmethod
    def load(cls, path) -> "FederatedFrontier":
        """Resume a frontier saved by `save`. Raises ValueError naming `path` for an unparsable,
        structurally malformed or statistically impossible file (a reset online clock, a promotion
        above its level, a forged Fisher sum, a non-numeric q, a record that fails FederatedRecord's
        boundary checks), and when the file was written under a different AISCI_FED_SECRET.
        OSError (missing/unreadable file) propagates unchanged."""
        with open(path, encoding="utf-8") as f:
            text = f.read()
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: malformed federated ledger (not valid JSON: {e})") from e
        if not isinstance(data, dict):
            raise ValueError(f"{path}: malformed federated ledger (top level must be a JSON object, "
                             f"got {type(data).__name__})")
        # Check the consortium key before rebuilding any record: a different key gives the same
        # candidate a different claim_id and the same (claim, site) a different dedup token, so a
        # resumed run would count a repeated measurement as fresh corroboration. Files written
        # before key_check existed cannot be fingerprint-checked; their SHARED records are still
        # re-hashed by FederatedRecord, so one under a different key fails on its claim_id, while
        # PRIVATE-only files load unverified.
        if "key_check" in data:
            current = _secret_fingerprint(_consortium_secret())
            if data["key_check"] != current:
                was = ("without a consortium secret" if data["key_check"] == "none"
                       else "under a different consortium secret")
                now = "unset" if current == "none" else "set"
                raise ValueError(
                    f"{path}: this federated ledger was written {was}, which does not match the "
                    f"current AISCI_FED_SECRET ({now}); its FDR family cannot be resumed under a "
                    f"different key (restore the original AISCI_FED_SECRET or start a new ledger "
                    f"file).")
        try:
            return cls._from_data(data)
        except (KeyError, TypeError, AttributeError) as e:
            raise ValueError(f"{path}: malformed federated ledger ({e!r})") from e
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e

    @classmethod
    def _from_data(cls, data: dict) -> "FederatedFrontier":
        online = data.get("online", False)
        if not isinstance(online, bool):
            raise ValueError(f"'online' must be true or false; got {online!r}")
        fr = cls(q=data["q"], dependence=data.get("dependence", "independent"), online=online)
        fr.records = {c: FederatedRecord.from_dict(r) for c, r in data["records"].items()}
        fr._sites = {c: dict(s) for c, s in data.get("sites", {}).items()}
        meta = data.get("meta", {})
        if not isinstance(meta, dict):
            raise ValueError(f"'meta' must be a JSON object; got {meta!r}")
        fr.meta = dict(meta)
        # Restore the dedup tokens. An OLD save file (pre-redaction) has no "counted" but its `sites`
        # was full/unredacted, so reconstruct the tokens from it -> no double-count on the first resume
        # of a legacy file. (New files persist redacted `sites`, so tokens MUST come from "counted".)
        if "counted" in data:
            counted = data["counted"]
            if not isinstance(counted, list) or not all(isinstance(t, str) for t in counted):
                raise ValueError("'counted' must be a list of strings")
            fr._counted = set(counted)
        else:
            sec = _consortium_secret()
            fr._counted = {_dedup_token(c, s, sec) for c, ss in fr._sites.items() for s in ss}
        claims = data.get("ledger_claims", {})
        if fr.online:                                    # restore the online clock so the stream resumes
            st = data.get("online_state")
            if st is None:
                if claims:                               # a clock silently reset to 0 re-opens alpha_1
                    raise ValueError("online ledger has claims but no 'online_state' (clock)")
                st = {"t": 0, "rejections": []}
            if not isinstance(st, dict):
                raise ValueError(f"'online_state' must be a JSON object; got {st!r}")
            fr.ledger = OnlineFDRLedger.from_dict({
                "alpha": fr.q, "w0": st.get("w0"), "t": st["t"],
                "rejections": st["rejections"], "claims": claims})
            # legacy files keyed the online ledger by per-site stream_id — restore the
            # stream -> claim map so their promotions still resolve; current files key by claim_id.
            fr._stream_claim = dict(data.get("stream_claim", {}))
            for sid in fr._stream_claim:
                if sid not in claims:
                    raise ValueError(f"stream_claim key {sid!r} has no entry in ledger_claims")
            fr._legacy_tested = set(fr._stream_claim.values())
            fr._corrob = {c: dict(e) for c, e in data.get("corroboration", {}).items()}
            for c, e in fr._corrob.items():
                n, best = e.get("n_sites"), e.get("best_p")
                if not isinstance(n, int) or isinstance(n, bool) or n < 1:
                    raise ValueError(f"corroboration {c!r}: 'n_sites' must be an integer >= 1; "
                                     f"got {n!r}")
                if not _is_real(best) or not math.isfinite(best) or not (0.0 < best <= 1.0):
                    raise ValueError(f"corroboration {c!r}: 'best_p' must be in (0, 1]; got {best!r}")
        else:
            fr.ledger = CumulativeFDRLedger.from_dict(
                {"q": fr.q, "dependence": fr.dependence, "claims": claims})
        return fr
