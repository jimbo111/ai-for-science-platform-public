"""The federated multi-party orchestrator (Phase 3) — the end-to-end shape.

N data-sensitive institutions ("sites") each run their OWN Phase-2 discovery campaign
on their OWN private knowledge graph (data never leaves the site). Each site exports
only redacted `FederatedRecord`s — at its chosen trust boundary — to a shared
`FederatedFrontier`, which merges them, controls the cumulative false-discovery rate
across the whole consortium, and exposes a federated warm-start so a promoted lead at
one org can seed another's next run WITHOUT any raw data exchange.

Keyless: the sites run in-process. In deployment each site is a separate tenant behind
its own boundary, exchanging records over a secure channel (the transport, SSO, and
per-tenant isolation are the deployment layer; this is the software shape). A1 stands:
the shared frontier is *pending consortium human review*, never auto-accepted.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field

from ..discovery.loop import DiscoveryLoop
from ..platform.campaign import _REPLICATE_SEED_STRIDE, DiscoveryCampaign
from ..platform.knowledge_graph import InMemoryKG
from .frontier import FederatedFrontier
from .records import FederatedRecord, RedactionPolicy


def partition_pool(pool, n_sites: int) -> list[list]:
    """Split a candidate pool into DISJOINT private per-site slices. The site count is clamped
    to the pool size so no site is ever silently handed another site's candidates:
    `pool[i::n] or pool` aliased the WHOLE pool into every excess site, breaking data isolation."""
    n_sites = int(n_sites)
    if n_sites < 1:
        # a non-positive site count silently collapsed an N-party run to one full-pool site;
        # that is a config error, not a clamp — fail loudly.
        raise ValueError(f"n_sites must be >= 1, got {n_sites}")
    pool = list(pool)
    if not pool:
        return [[] for _ in range(n_sites)]
    n = min(n_sites, len(pool))                            # clamp the OVER case (more sites than pool)
    return [pool[i::n] for i in range(n)]


def site_seeds(site_id: str) -> tuple[int, tuple[int, int, int]]:
    """(seed0, replicate_seeds) for an in-process site's DiscoveryCampaign, derived from
    sha256(site_id). With one shared seed every in-process site that tests the same candidate
    drew the same simulator noise and reported the same p, which Fisher's method then counted as
    independent corroboration. Site h = int(sha256[:12], 16) gets seed block 4h for its primary
    run and blocks 4h+1..4h+3 for its replicates (block k starts at _REPLICATE_SEED_STRIDE * k),
    so distinct hashes never share a block and DiscoveryCampaign's overlap check always passes."""
    h = int(hashlib.sha256(str(site_id).encode("utf-8")).hexdigest()[:12], 16)
    k = 4 * h
    return _REPLICATE_SEED_STRIDE * k, (k + 1, k + 2, k + 3)


@dataclass
class FederatedSite:
    site_id: str
    domain: object                                          # the site's Domain (oracle + pool)
    objective: str | None = None
    policy: str = RedactionPolicy.PRIVATE                   # this site's export trust boundary
    campaign: DiscoveryCampaign | None = None               # its local Phase-2 campaign (private KG)


@dataclass
class FederatedResult:
    site_results: dict = field(default_factory=dict)        # site_id -> CampaignResult
    frontier: FederatedFrontier = None
    promoted: list = field(default_factory=list)            # records on the shared frontier
    run_claim_ids: list = field(default_factory=list)       # claim ids ingested by THIS run, in order

    def stats(self) -> dict:
        return self.frontier.stats() if self.frontier else {}


class FederatedCampaign:
    def __init__(self, sites, *, q: float | None = None, dependence: str | None = None,
                 build_loop=None, rounds: int = 5, fdr_q: float | None = None, log=None,
                 online: bool | None = None, frontier: FederatedFrontier | None = None,
                 frontier_path=None):
        """`q` is the consortium FDR target of the SHARED frontier (per-site gates are unchanged);
        `fdr_q` is a deprecated alias for it (in DiscoveryCampaign `fdr_q` is the per-site
        portfolio level) and must agree with `q` when both are given. online=True -> LORD++
        irrevocable promotion; otherwise the snapshot BH/BY view. Unset values default to
        q=0.05, dependence='independent', online=False.

        Pass a loaded `frontier` to RESUME a cumulative family; the frontier's own q/dependence/
        online govern, and any of them also passed here must match it (ValueError otherwise, so a
        requested guarantee is never silently replaced). With `frontier_path`, run() saves the
        frontier there before it writes the audit event. Site ids must be unique and every site
        policy must be RedactionPolicy.PRIVATE or SHARED (ValueError before any site runs)."""
        self.sites = list(sites)
        dup = sorted(sid for sid, n in Counter(s.site_id for s in self.sites).items() if n > 1)
        if dup:
            raise ValueError(f"site ids must be unique; duplicated: {dup}")
        bad = [(s.site_id, s.policy) for s in self.sites
               if s.policy not in (RedactionPolicy.PRIVATE, RedactionPolicy.SHARED)]
        if bad:
            raise ValueError(f"unknown site policy {bad}; choose {RedactionPolicy.PRIVATE!r} or "
                             f"{RedactionPolicy.SHARED!r}")
        if q is not None and fdr_q is not None and q != fdr_q:
            raise ValueError(f"q={q!r} and fdr_q={fdr_q!r} disagree; fdr_q is an alias for q here, "
                             f"pass one of them")
        eff_q = fdr_q if fdr_q is not None else q
        if frontier is not None:
            asked = {"q": eff_q, "dependence": dependence, "online": online}
            have = {"q": frontier.q, "dependence": frontier.dependence, "online": frontier.online}
            diff = [f"{k}={asked[k]!r} (frontier has {have[k]!r})"
                    for k in asked if asked[k] is not None and asked[k] != have[k]]
            if diff:
                raise ValueError("the passed frontier governs this run, but "
                                 + ", ".join(diff) + " was requested")
            self.frontier = frontier
        else:
            self.frontier = FederatedFrontier(
                q=0.05 if eff_q is None else eff_q,
                dependence="independent" if dependence is None else dependence,
                online=bool(online))
        self.rounds = rounds
        self.log = log                                      # provenance for the federated run
        self.frontier_path = frontier_path
        self._build_loop = build_loop or (lambda sim: DiscoveryLoop(sim, replicates=2))
        self._campaigns: dict[str, DiscoveryCampaign] = {}

    def site_campaign(self, site_id: str) -> DiscoveryCampaign:
        """The site's local Phase-2 campaign (its OWN private knowledge graph)."""
        return self._campaigns[site_id]

    def run(self) -> FederatedResult:
        results = {}
        run_claims: list[str] = []
        for site in self.sites:
            camp = site.campaign
            if camp is None:                                # in-process site: its own seed blocks
                seed0, reps = site_seeds(site.site_id)
                camp = DiscoveryCampaign(kg=InMemoryKG(), build_loop=self._build_loop,
                                         rounds=self.rounds, log=self.log, seed0=seed0,
                                         replicate_seeds=reps)
            self._campaigns[site.site_id] = camp
            obj = site.objective or site.domain.objectives[0]
            res = camp.run(site.domain, objective=obj)
            results[site.site_id] = res
            if not res.discovery.best:
                # nothing was evaluated (an empty pool, or a safety-flagged step that did not run):
                # no test ran, so no claim enters the family (it used to export the claim for '')
                continue
            # export ONLY a redacted record across the boundary (raw data stays at the site)
            rec = FederatedRecord.from_campaign_result(res, site=site.site_id, policy=site.policy)
            self.frontier.ingest(rec)
            if rec.claim_id not in run_claims:
                run_claims.append(rec.claim_id)
        promoted = self.frontier.promoted_records()
        # Persist BEFORE the audit event: the log must never announce decisions (online: irrevocable
        # promotions) that the durable ledger does not hold. A crash between the two now leaves a
        # saved ledger without its event, which is recoverable; the reverse was not.
        if self.frontier_path is not None:
            self.frontier.save(self.frontier_path)
        if self.log is not None:                            # audit the consortium decision
            v = self.frontier.ledger.verdict()
            payload = {
                "sites": [s.site_id for s in self.sites], "family": v["n"],
                # n_promoted is the ACTUAL shared frontier (accepted-filtered), consistent with
                # the `promoted` list below; bh_rejected is the raw FDR-procedure count. Logging
                # the BH count as n_promoted contradicted the list.
                "n_promoted": len(promoted), "bh_rejected": v["n_promoted"], "method": v["method"],
                "promoted": [r.claim_id for r in promoted],
                "run_claims": list(run_claims),             # claims this run tested (family may be larger)
                "accepted": {sid: bool(r.accepted) for sid, r in results.items()},
            }
            if self.frontier.online:                        # display-only, never FDR-tested
                payload["corroboration"] = self.frontier.stats().get("corroboration", {})
            self.log.record("federated_frontier", payload)
        return FederatedResult(site_results=results, frontier=self.frontier, promoted=promoted,
                               run_claim_ids=run_claims)

    def warm_start(self, domain: str, objective: str, k: int = 8) -> list[str]:
        """Federated warm-start for a (new or returning) site: the shared frontier's
        promoted, structure-shared leads for (domain, objective)."""
        return self.frontier.warm_start(domain, objective, k=k)
