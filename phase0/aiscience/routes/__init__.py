"""The API's route modules, one per screen, and the payload builders they share.

Each public module here (a name without a leading underscore) defines one
`fastapi.APIRouter` named `router`; `aiscience.api` includes every router that
`all_routers()` returns, so a new route file needs no edit anywhere else. The
CSP/security-header and AISCI_API_TOKEN middleware sit on the app, so they cover a
discovered router's routes the same way they cover the app's own.

Route modules read the process state (the Copilot, the job registry) through the
`aiscience.api` module at request time (`api._cop()`, `api.jobs_registry()`), never by
keeping a reference taken at import, so tests that replace `api._copilot` or `api._jobs`
reach them.

The underscore modules (`_payload_claims`, `_payload_runs`) are plain functions that
build response bodies; they import neither fastapi nor the retrieval stack, so the CLI
can use them. Importing this package imports no route module and no fastapi:
`all_routers()` does those imports when it is called.
"""
from __future__ import annotations

import importlib
import pkgutil


def route_module_names() -> list[str]:
    """The public module names of this package, sorted (the order routers are included in)."""
    return sorted(m.name for m in pkgutil.iter_modules(__path__)
                  if not m.name.startswith("_"))


def all_routers() -> list:
    """Import every public module of this package, in sorted name order, and return each
    module's `router`. A public module without a `router` is an error, not skipped."""
    routers = []
    for name in route_module_names():
        mod = importlib.import_module(f"{__name__}.{name}")
        router = getattr(mod, "router", None)
        if router is None:
            raise ImportError(f"{mod.__name__} defines no `router`")
        routers.append(router)
    return routers
