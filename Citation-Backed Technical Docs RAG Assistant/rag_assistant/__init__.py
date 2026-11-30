"""Citation-backed technical documentation retrieval assistant."""

from .ingestion import DocumentChunk, ingest_paths
from .retrieval import LocalIndex, SearchResult
from .generation import GroundedAnswerer

__all__ = ["DocumentChunk", "GroundedAnswerer", "LocalIndex", "SearchResult", "ingest_paths"]
