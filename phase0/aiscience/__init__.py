"""aiscience — Phase 0: a grounded research copilot for AI-for-Science.

Runs keyless out of the box on the local paper corpus using stub providers
(stdlib + numpy). Swap to the real self-hosted stack (vLLM + SPECTER2/BGE +
Qdrant) via environment config — see aiscience.config.

Package map (see ../architecture/01-reference-architecture.md):
  models/      -> Inference plane   (LLM gateway, embeddings, verifiers)
  knowledge/   -> Knowledge plane   (ingest, store, retrieval, rerank, citation verify)
  reasoning/   -> Reasoning plane   (Belief world-model, ExperimentScheduler, hypotheses)
  governance/  -> Governance plane  (the JSONL run log)
  discovery/   -> Phase-1 closed in-silico discovery loop (oracles, surrogates, conformal)
  platform/    -> Phase-2 cross-domain campaigns, knowledge graph, research program
  federated/   -> Phase-3 federated consortium (redacted records, cumulative-FDR frontier)
  web/         -> static web UI served by api.py
plus app.py (the Copilot facade), cli.py, api.py (FastAPI app), jobs.py (background jobs),
config.py (Settings from AISCI_* env vars), surface.py (labels the API and CLI share)
and types.py.
"""

__version__ = "0.0.1"
