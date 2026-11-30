"""Phase 2 — the Platform: a multi-domain campaign orchestrator and the research program,
on top of the Phase-1 discovery loop.

  domains.py         cross-domain plugins (chemistry / optimization / biology), a Domain registry
  knowledge_graph.py findings and research-program claims written back to a graph; warm_start
                     seeds a new run from promoted sources for the SAME (domain, objective)
  elo.py             pairwise Elo tournament ranking of candidates/hypotheses (display only)
  governance.py      hardening: independent-replication gate, RO-Crate provenance dict, dual-use safety
  campaign.py        the campaign orchestrator: one domain or a sweep of several, each step
                     safety screen -> warm-start -> discover -> replication gate -> write back to
                     the graph, with portfolio FDR deciding which findings are labelled promoted
  program.py         the budgeted research program (propose -> test -> stream-level BH -> held-out
                     replication -> promote)

Compounding is per (domain, objective): a sweep shares one graph, but the shipped domains have
disjoint objective names, so a finding in one domain never seeds another. Copilot.campaign builds a
new DiscoveryCampaign per call and persists only kg.json; DiscoveryCampaign.save/load_state (a
resumable checkpoint) are called only from tests, so no user path resumes a sweep.

Heavy production infra (Temporal, Neo4j server, K8s/Helm, multi-GPU serving, Vault/Harbor) is the
deployment layer specced in architecture/06 + 08; these modules are the self-hostable, keyless
software substance with swap-ready interfaces.
"""
