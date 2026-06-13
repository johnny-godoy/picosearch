"""PicoSearch: A tiny semantic search engine using keyword extraction and BM25 retrieval."""

from .main import PicoSearch
from .schemas import SearchRequestValidator, SearchResult

__version__ = "0.1.0"

__all__ = ["PicoSearch", "SearchRequestValidator", "SearchResult"]
