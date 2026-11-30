"""The knowledge screen: GET /ledger (the persisted hypothesis ledger) and GET /kg (the
knowledge graph). Both name the oracle behind each claim or card, falling back on the
Copilot's current domain registry where nothing stored one."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ._payload_claims import kg_payload, ledger_payload
from ._payload_runs import _domain_registry

# The api module's logger, so these warnings keep the logger name they had before the split.
log = logging.getLogger("aiscience.api")

router = APIRouter()


@router.get("/ledger")
def ledger() -> dict:
    from .. import api
    cop = api._cop()
    path = Path(cop.settings.data_dir) / "ledger.json"
    # HypothesisLedger.save replaces the file atomically, so a concurrent research job cannot
    # make a read fail: a file that fails here is malformed and will fail every time.
    try:
        return ledger_payload(path, registry=lambda: _domain_registry(cop))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        log.warning("ledger.json unreadable: %s: %s", type(e).__name__, e)
        raise HTTPException(500, f"ledger.json is unreadable or malformed ({type(e).__name__}); "
                                 "it will not recover by retrying") from None


@router.get("/kg")
def kg() -> dict:
    from .. import api
    cop = api._cop()
    try:
        g = cop.kg                       # loads data_dir/kg.json on first use
    except (OSError, ValueError) as e:
        log.warning("kg.json unreadable: %s: %s", type(e).__name__, e)
        raise HTTPException(500, f"kg.json is unreadable or malformed ({type(e).__name__}); "
                                 "see the server log") from None
    return kg_payload(g, registry=lambda: _domain_registry(cop))
