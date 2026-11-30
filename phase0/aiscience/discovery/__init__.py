"""Phase 1 — the closed discovery loop.

hypothesize -> test in-silico -> update a belief-with-uncertainty -> choose the
most informative next test -> iterate, until a candidate is confidently best.
Built on the two Phase-0 shapes (Belief + parallel content-addressed Scheduler)
with a swappable Simulator (stub offline, RDKit for real chemistry).
"""
