"""Governance layer: append-only provenance/audit trail outside the agent's mutate path."""
from .provenance import RunLog

__all__ = ["RunLog"]
