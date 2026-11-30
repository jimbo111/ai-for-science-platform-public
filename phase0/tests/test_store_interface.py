"""Store interface: QdrantVectorStore exposes every public method of InMemoryVectorStore.

The check is on method NAMES only and runs keyless (qdrant_store.py imports qdrant_client lazily),
so it catches interface drift without the optional dependency: a retrieval method added to InMemory
but not Qdrant crashes AISCI_STORE=qdrant at runtime (query_idf_coverage once did exactly that).
Matching names do not make the stores rank identically; ranking behaviour of the in-memory store is
pinned in test_knowledge.py.
"""
from __future__ import annotations

from aiscience.knowledge.qdrant_store import QdrantVectorStore
from aiscience.knowledge.store import InMemoryVectorStore


def _public_methods(cls) -> set[str]:
    return {n for n in dir(cls) if not n.startswith("_") and callable(getattr(cls, n))}


def test_qdrant_has_every_inmemory_public_method():
    missing = _public_methods(InMemoryVectorStore) - _public_methods(QdrantVectorStore)
    assert not missing, f"QdrantVectorStore is missing InMemory retrieval methods (drift): {missing}"


def test_inmemory_zero_vector_query_has_no_dense_hits(store, retriever):
    # A query with no ASCII alphanumerics embeds to the zero vector under the stub embedder;
    # it must not return the first corpus rows at score 0.0.
    assert store.dense_search("量子化学", 3) == []
    assert retriever.retrieve("量子化学") == []
