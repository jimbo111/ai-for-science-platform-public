"""Phase 3 — federated, multi-party discovery (architecture 08 Phase 3 / 19).

The product thesis is *data never leaves the customer*. Phase 3 extends that from
one site to N data-sensitive institutions compounding into ONE shared discovery
frontier, exporting a redacted record per site instead of raw data:

  - `ledger`     : cumulative cross-site/cross-sweep FDR, snapshot BH/BY (the deferred A2 item).
  - `online_fdr` : LORD++ online FDR with irrevocable promotion (FederatedFrontier(online=True),
                   `cli federated --online`).
  - `records`    : the exported finding + a redaction policy (PRIVATE drops the structure).
  - `frontier`   : the coordinator — merge, cumulative-FDR-gate, federated warm-start.
  - `campaign`   : the orchestrator — N in-process sites -> shared frontier -> warm-start.
  - `privacy`    : a differential-privacy accountant + a secure-aggregation skeleton. Nothing in
                   this package calls it: a site's record carries its exact p-value and score
                   across the boundary, PRIVATE included (only the structure is withheld).

Keyless + pure-Python: the N sites are simulated in-process so the whole shape is
TDD-testable offline. What needs real deployment infra (mTLS transport, SSO /
per-tenant isolation, HPC, signed model registry, hardened crypto MPC/HE, GxP/HIPAA
posture) is flagged in each module's docstring and NOT claimed here. A1 still stands:
federation pools in-silico evidence under joint FDR control; it does not make it real.
"""
