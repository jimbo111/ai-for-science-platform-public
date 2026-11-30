"""Knowledge plane: corpus ingest -> vector store -> hybrid retrieval -> cited answer."""
from .ingest import load_corpus, build_chunks
from .store import InMemoryVectorStore, build_store
from .retrieval import Retriever
from .citations import verify_answer

__all__ = [
    "load_corpus", "build_chunks", "InMemoryVectorStore", "build_store",
    "Retriever", "verify_answer",
]
