"""Per-screen route modules: splitting the API into them must not change what it serves.

`aiscience.api` keeps the app, its middleware and process state, `/`, /health and /livez; the
other routes live in `aiscience.routes.<screen>` modules that `routes.all_routers()` discovers.
These tests pin the published schema to a snapshot of /openapi.json taken on the tree before the
split, check the discovery, the token coverage of discovered routes, the request-time state
lookup, and that the payload modules import without fastapi."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.routing import APIRoute, APIRouter  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from aiscience import api, routes  # noqa: E402
from aiscience.jobs import JobRegistry  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLIT_MODULES = ("ask", "hypothesize", "knowledge", "library", "research")
POST_SPLIT_PATHS = {"/jobs/{job_id}/cancel"}

# app.openapi() on the commit before the split (json round-tripped, keys sorted).
# Later additive changes to these paths are marked where they are added (e.g. the /corpus/search
# filters).
PRE_SPLIT_OPENAPI = {'components': {'schemas': {'AskReq': {'properties': {'k': {'default': 6,
                                                                'maximum': 50.0,
                                                                'minimum': 1.0,
                                                                'title': 'K',
                                                                'type': 'integer'},
                                                          'question': {'maxLength': 4000,
                                                                       'minLength': 1,
                                                                       'title': 'Question',
                                                                       'type': 'string'}},
                                           'required': ['question'],
                                           'title': 'AskReq',
                                           'type': 'object'},
                                'HTTPValidationError': {'properties': {'detail': {'items': {'$ref': '#/components/schemas/ValidationError'},
                                                                                  'title': 'Detail',
                                                                                  'type': 'array'}},
                                                        'title': 'HTTPValidationError',
                                                        'type': 'object'},
                                'HypReq': {'properties': {'goal': {'maxLength': 4000,
                                                                   'minLength': 1,
                                                                   'title': 'Goal',
                                                                   'type': 'string'},
                                                          'n': {'default': 5,
                                                                'maximum': 50.0,
                                                                'minimum': 1.0,
                                                                'title': 'N',
                                                                'type': 'integer'}},
                                           'required': ['goal'],
                                           'title': 'HypReq',
                                           'type': 'object'},
                                'ResearchReq': {'properties': {'budget_evaluations': {'default': 2000,
                                                                                      'maximum': 200000.0,
                                                                                      'minimum': 1.0,
                                                                                      'title': 'Budget '
                                                                                               'Evaluations',
                                                                                      'type': 'integer'},
                                                               'budget_seconds': {'default': 600.0,
                                                                                  'exclusiveMinimum': 0.0,
                                                                                  'maximum': 7200.0,
                                                                                  'title': 'Budget '
                                                                                           'Seconds',
                                                                                  'type': 'number'},
                                                               'domains': {'anyOf': [{'items': {'type': 'string'},
                                                                                      'type': 'array'},
                                                                                     {'type': 'null'}],
                                                                           'title': 'Domains'},
                                                               'goal': {'minLength': 1,
                                                                        'title': 'Goal',
                                                                        'type': 'string'},
                                                               'literature': {'default': False,
                                                                              'title': 'Literature',
                                                                              'type': 'boolean'},
                                                               'q': {'default': 0.1,
                                                                     'exclusiveMaximum': 1.0,
                                                                     'exclusiveMinimum': 0.0,
                                                                     'title': 'Q',
                                                                     'type': 'number'},
                                                               'rounds': {'default': 3,
                                                                          'maximum': 20.0,
                                                                          'minimum': 1.0,
                                                                          'title': 'Rounds',
                                                                          'type': 'integer'}},
                                                'required': ['goal'],
                                                'title': 'ResearchReq',
                                                'type': 'object'},
                                'ValidationError': {'properties': {'ctx': {'title': 'Context',
                                                                           'type': 'object'},
                                                                   'input': {'title': 'Input'},
                                                                   'loc': {'items': {'anyOf': [{'type': 'string'},
                                                                                               {'type': 'integer'}]},
                                                                           'title': 'Location',
                                                                           'type': 'array'},
                                                                   'msg': {'title': 'Message',
                                                                           'type': 'string'},
                                                                   'type': {'title': 'Error Type',
                                                                            'type': 'string'}},
                                                    'required': ['loc', 'msg', 'type'],
                                                    'title': 'ValidationError',
                                                    'type': 'object'}}},
     'info': {'title': 'AI-for-Science Platform API', 'version': '0.0.1'},
     'openapi': '3.1.0',
     'paths': {'/ask': {'post': {'operationId': 'ask_ask_post',
                                 'requestBody': {'content': {'application/json': {'schema': {'$ref': '#/components/schemas/AskReq'}}},
                                                 'required': True},
                                 'responses': {'200': {'content': {'application/json': {'schema': {'additionalProperties': True,
                                                                                                   'title': 'Response '
                                                                                                            'Ask '
                                                                                                            'Ask '
                                                                                                            'Post',
                                                                                                   'type': 'object'}}},
                                                       'description': 'Successful Response'},
                                               '422': {'content': {'application/json': {'schema': {'$ref': '#/components/schemas/HTTPValidationError'}}},
                                                       'description': 'Validation Error'}},
                                 'summary': 'Ask'}},
               '/corpus/search': {'get': {'operationId': 'corpus_search_corpus_search_get',
                                          # q optional: an empty q browses a category or years
                                          'parameters': [{'in': 'query',
                                                          'name': 'q',
                                                          'required': False,
                                                          'schema': {'default': '',
                                                                     'title': 'Q',
                                                                     'type': 'string'}},
                                                         {'in': 'query',
                                                          'name': 'k',
                                                          'required': False,
                                                          'schema': {'default': 10,
                                                                     'maximum': 30,
                                                                     'minimum': 1,
                                                                     'title': 'K',
                                                                     'type': 'integer'}},
                                                         # Optional filters
                                                         {'in': 'query',
                                                          'name': 'category',
                                                          'required': False,
                                                          'schema': {'anyOf': [{'maxLength': 200,
                                                                                'minLength': 1,
                                                                                'type': 'string'},
                                                                               {'type': 'null'}],
                                                                     'title': 'Category'}},
                                                         {'in': 'query',
                                                          'name': 'year_from',
                                                          'required': False,
                                                          'schema': {'anyOf': [{'maximum': 9999,
                                                                                'minimum': 0,
                                                                                'type': 'integer'},
                                                                               {'type': 'null'}],
                                                                     'title': 'Year From'}},
                                                         {'in': 'query',
                                                          'name': 'year_to',
                                                          'required': False,
                                                          'schema': {'anyOf': [{'maximum': 9999,
                                                                                'minimum': 0,
                                                                                'type': 'integer'},
                                                                               {'type': 'null'}],
                                                                     'title': 'Year To'}},
                                                         # Browse paging
                                                         {'in': 'query',
                                                          'name': 'offset',
                                                          'required': False,
                                                          'schema': {'default': 0,
                                                                     'minimum': 0,
                                                                     'title': 'Offset',
                                                                     'type': 'integer'}}],
                                          'responses': {'200': {'content': {'application/json': {'schema': {'additionalProperties': True,
                                                                                                            'title': 'Response '
                                                                                                                     'Corpus '
                                                                                                                     'Search '
                                                                                                                     'Corpus '
                                                                                                                     'Search '
                                                                                                                     'Get',
                                                                                                            'type': 'object'}}},
                                                                'description': 'Successful '
                                                                               'Response'},
                                                        '422': {'content': {'application/json': {'schema': {'$ref': '#/components/schemas/HTTPValidationError'}}},
                                                                'description': 'Validation Error'}},
                                          'summary': 'Corpus Search'}},
               '/corpus/stats': {'get': {'operationId': 'corpus_stats_corpus_stats_get',
                                         'responses': {'200': {'content': {'application/json': {'schema': {'additionalProperties': True,
                                                                                                           'title': 'Response '
                                                                                                                    'Corpus '
                                                                                                                    'Stats '
                                                                                                                    'Corpus '
                                                                                                                    'Stats '
                                                                                                                    'Get',
                                                                                                           'type': 'object'}}},
                                                               'description': 'Successful '
                                                                              'Response'}},
                                         'summary': 'Corpus Stats'}},
               '/domains': {'get': {'operationId': 'domains_domains_get',
                                    'responses': {'200': {'content': {'application/json': {'schema': {'items': {},
                                                                                                      'title': 'Response '
                                                                                                               'Domains '
                                                                                                               'Domains '
                                                                                                               'Get',
                                                                                                      'type': 'array'}}},
                                                          'description': 'Successful Response'}},
                                    'summary': 'Domains'}},
               '/health': {'get': {'description': 'Readiness. While no Copilot exists, start its '
                                                  'build in the background (once) and answer\n'
                                                  '503 {"status": "indexing"} without waiting; if '
                                                  'the last build failed and none is running,\n'
                                                  'answer 500 with its message (a later request '
                                                  'that needs the Copilot retries the build).\n'
                                                  'That branch runs on the event loop and never '
                                                  'calls `_cop()` (`_start_build` only takes\n'
                                                  '`_build.lock` briefly); the ready body goes to '
                                                  'a threadpool thread, because\n'
                                                  '`_corpus_papers` can fall back to reading the '
                                                  'corpus.',
                                   'operationId': 'health_health_get',
                                   'responses': {'200': {'content': {'application/json': {'schema': {}}},
                                                         'description': 'Successful Response'}},
                                   'summary': 'Health'}},
               '/hypothesize': {'post': {'operationId': 'hypothesize_hypothesize_post',
                                         'requestBody': {'content': {'application/json': {'schema': {'$ref': '#/components/schemas/HypReq'}}},
                                                         'required': True},
                                         'responses': {'200': {'content': {'application/json': {'schema': {'additionalProperties': True,
                                                                                                           'title': 'Response '
                                                                                                                    'Hypothesize '
                                                                                                                    'Hypothesize '
                                                                                                                    'Post',
                                                                                                           'type': 'object'}}},
                                                               'description': 'Successful '
                                                                              'Response'},
                                                       '422': {'content': {'application/json': {'schema': {'$ref': '#/components/schemas/HTTPValidationError'}}},
                                                               'description': 'Validation Error'}},
                                         'summary': 'Hypothesize'}},
               '/jobs': {'get': {'operationId': 'jobs_jobs_get',
                                 'responses': {'200': {'content': {'application/json': {'schema': {'items': {},
                                                                                                   'title': 'Response '
                                                                                                            'Jobs '
                                                                                                            'Jobs '
                                                                                                            'Get',
                                                                                                   'type': 'array'}}},
                                                       'description': 'Successful Response'}},
                                 'summary': 'Jobs'}},
               '/jobs/{job_id}': {'get': {'operationId': 'job_jobs__job_id__get',
                                          'parameters': [{'in': 'path',
                                                          'name': 'job_id',
                                                          'required': True,
                                                          'schema': {'title': 'Job Id',
                                                                     'type': 'string'}}],
                                          'responses': {'200': {'content': {'application/json': {'schema': {'additionalProperties': True,
                                                                                                            'title': 'Response '
                                                                                                                     'Job '
                                                                                                                     'Jobs  '
                                                                                                                     'Job '
                                                                                                                     'Id  '
                                                                                                                     'Get',
                                                                                                            'type': 'object'}}},
                                                                'description': 'Successful '
                                                                               'Response'},
                                                        '422': {'content': {'application/json': {'schema': {'$ref': '#/components/schemas/HTTPValidationError'}}},
                                                                'description': 'Validation Error'}},
                                          'summary': 'Job'}},
               '/kg': {'get': {'operationId': 'kg_kg_get',
                               'responses': {'200': {'content': {'application/json': {'schema': {'additionalProperties': True,
                                                                                                 'title': 'Response '
                                                                                                          'Kg '
                                                                                                          'Kg '
                                                                                                          'Get',
                                                                                                 'type': 'object'}}},
                                                     'description': 'Successful Response'}},
                               'summary': 'Kg'}},
               '/ledger': {'get': {'operationId': 'ledger_ledger_get',
                                   'responses': {'200': {'content': {'application/json': {'schema': {'additionalProperties': True,
                                                                                                     'title': 'Response '
                                                                                                              'Ledger '
                                                                                                              'Ledger '
                                                                                                              'Get',
                                                                                                     'type': 'object'}}},
                                                         'description': 'Successful Response'}},
                                   'summary': 'Ledger'}},
               '/livez': {'get': {'description': 'Liveness for the container probe: answers at '
                                                 'once and never touches the Copilot. It runs\n'
                                                 'on the event loop, so it needs no threadpool '
                                                 'thread (requests waiting on `_cop_lock` may\n'
                                                 'hold all of them).',
                                  'operationId': 'livez_livez_get',
                                  'responses': {'200': {'content': {'application/json': {'schema': {'additionalProperties': True,
                                                                                                    'title': 'Response '
                                                                                                             'Livez '
                                                                                                             'Livez '
                                                                                                             'Get',
                                                                                                    'type': 'object'}}},
                                                        'description': 'Successful Response'}},
                                  'summary': 'Livez'}},
               '/research': {'post': {'operationId': 'research_research_post',
                                      'requestBody': {'content': {'application/json': {'schema': {'$ref': '#/components/schemas/ResearchReq'}}},
                                                      'required': True},
                                      'responses': {'202': {'content': {'application/json': {'schema': {'additionalProperties': True,
                                                                                                        'title': 'Response '
                                                                                                                 'Research '
                                                                                                                 'Research '
                                                                                                                 'Post',
                                                                                                        'type': 'object'}}},
                                                            'description': 'Successful Response'},
                                                    '422': {'content': {'application/json': {'schema': {'$ref': '#/components/schemas/HTTPValidationError'}}},
                                                            'description': 'Validation Error'}},
                                      'summary': 'Research'}}}}


def _openapi() -> dict:
    return json.loads(json.dumps(api.app.openapi()))


def _split_paths() -> set:
    """The schema paths of the app's own routes plus those of the five split-out modules (a
    route module added later is not part of the snapshot)."""
    own = {r.path for r in api.app.router.routes
           if isinstance(r, APIRoute) and r.include_in_schema
           and not r.endpoint.__module__.startswith("aiscience.routes.")}
    for name in SPLIT_MODULES:
        mod = sys.modules[f"aiscience.routes.{name}"]
        own |= {r.path for r in mod.router.routes if isinstance(r, APIRoute)}
    return own


def test_openapi_lists_the_pre_split_paths_methods_and_schemas():
    now = _openapi()
    assert now["info"] == PRE_SPLIT_OPENAPI["info"]
    assert now["openapi"] == PRE_SPLIT_OPENAPI["openapi"]
    # Routes added after the split are not in the snapshot.
    assert POST_SPLIT_PATHS <= _split_paths()
    assert _split_paths() - POST_SPLIT_PATHS == set(PRE_SPLIT_OPENAPI["paths"])
    for path, ops in PRE_SPLIT_OPENAPI["paths"].items():
        assert now["paths"].get(path) == ops, path
    for name, schema in PRE_SPLIT_OPENAPI["components"]["schemas"].items():
        assert now["components"]["schemas"].get(name) == schema, name


def test_all_routers_finds_every_route_module():
    names = routes.route_module_names()
    assert names == sorted(names)
    assert set(SPLIT_MODULES) <= set(names)
    assert not any(n.startswith("_") for n in names)
    found = routes.all_routers()
    assert len(found) == len(names) >= 5
    assert all(isinstance(r, APIRouter) for r in found)
    assert found == [sys.modules[f"aiscience.routes.{n}"].router for n in names]


def test_a_new_route_file_is_discovered_without_other_edits(tmp_path, monkeypatch):
    (tmp_path / "zz_extra.py").write_text(
        "from fastapi import APIRouter\nrouter = APIRouter()\n"
        "@router.get('/zz-extra')\ndef zz_extra() -> dict:\n    return {'ok': True}\n",
        encoding="utf-8")
    (tmp_path / "_zz_private.py").write_text("raise AssertionError('imported')\n", encoding="utf-8")
    monkeypatch.setattr(routes, "__path__", [*routes.__path__, str(tmp_path)])
    try:
        assert "zz_extra" in routes.route_module_names()
        assert "_zz_private" not in routes.route_module_names()
        extra = routes.all_routers()[-1]
        assert [r.path for r in extra.routes] == ["/zz-extra"]
    finally:
        sys.modules.pop("aiscience.routes.zz_extra", None)


def test_importing_the_package_and_payload_modules_needs_no_fastapi():
    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('fastapi', 'starlette'):\n"
        "            raise ImportError('blocked: ' + name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import aiscience.routes, aiscience.routes._payload_runs, aiscience.routes._payload_claims\n"
        "from aiscience.routes._payload_runs import _program_result_dict, domains_payload\n"
        "from aiscience.routes._payload_claims import ledger_payload, kg_payload\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('fastapi', 'starlette')\n"
        "       or m.startswith('aiscience.knowledge.retrieval')\n"
        "       or m in ('aiscience.api', 'aiscience.routes.ask')]\n"
        "print(bad)\n")
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                          env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "[]"


def test_ledger_payload_of_a_missing_file_is_an_empty_ledger(tmp_path):
    from aiscience.routes._payload_claims import ledger_payload
    body = ledger_payload(tmp_path / "missing.json")
    assert set(body) == {"counts", "entries", "lessons_items", "fdr"} and body["entries"] == []


def test_the_token_covers_every_discovered_route(monkeypatch):
    monkeypatch.setenv("AISCI_API_TOKEN", "s3cret")
    monkeypatch.setattr(api, "_copilot", None)
    client = TestClient(api.app)
    checked = 0
    for router in routes.all_routers():
        for r in router.routes:
            path = r.path.replace("{job_id}", "nope")
            for method in r.methods:
                resp = client.request(method, path)
                assert resp.status_code == 401, (method, path)
                assert "frame-ancestors 'none'" in resp.headers.get("content-security-policy", "")
                checked += 1
    assert checked >= 10              # the ten pre-split routes outside api.py, at least
    assert client.get("/livez").status_code == 200


def test_route_modules_read_state_through_the_api_module(monkeypatch):
    reg = JobRegistry()
    monkeypatch.setattr(api, "_jobs", reg)
    jid = reg.submit("other", lambda _job: {"n": 1}, {})
    client = TestClient(api.app)
    assert client.get(f"/jobs/{jid}").status_code == 200
    monkeypatch.setattr(api, "_jobs", None)               # created again on first use
    assert client.get(f"/jobs/{jid}").status_code == 404
    assert isinstance(api._jobs, JobRegistry) and api.jobs_registry() is api._jobs

    def no_cop():
        raise RuntimeError("cop asked")

    monkeypatch.setattr(api, "_cop", no_cop)            # looked up per request, not at import
    assert client.post("/ask", json={"question": "q"}).status_code == 500


def test_old_api_names_are_the_route_module_objects():
    from aiscience.routes import ask, hypothesize, library, research
    assert api.ask is ask.ask and api.AskReq is ask.AskReq
    assert api.hypothesize is hypothesize.hypothesize and api.HypReq is hypothesize.HypReq
    assert api._corpus_papers is library._corpus_papers
    assert api.ResearchReq is research.ResearchReq
