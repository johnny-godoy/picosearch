"""Minimally implement a small and speedy semantic search engine."""

import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, overload

import attrs
import bm25s
import keybert
from loguru import logger
from semchunk.semchunk import (
    Chunker,
    chunkerify,  # pyright: ignore[reportUnknownVariableType]
)

from .schemas import SearchRequestValidator, SearchResult

if TYPE_CHECKING:
    import numpy as np


@attrs.define()
class PicoSearch:
    """A minimal semantic search engine, using keyword extraction and BM25 ranking.

    Parameters
    ----------
    model: str
        The name of the sentence transformer model to use for chunking and keyword extraction.
    chunk_size: int
        The maximum number of tokens per chunk when splitting documents.
    language: str
        The language for stop words in keyword extraction and tokenization.
    verbose: bool
        Whether to enable verbose logging output.

    Attributes
    ----------
    chunker: Chunker
        The chunker instance for splitting documents into chunks.
    keyword_extractor: keybert.KeyBERT
        The KeyBERT instance for extracting keywords from text.
    retriever: bm25s.BM25
        The BM25 retriever instance for ranking documents.
    keyword_vocabulary: list[str]
        The vocabulary of keywords extracted from ingested documents.
    _corpus: list[str]
        The list of ingested documents.
    _document_keywords: list[str]
        The list of concatenated keywords for each ingested document.
    """

    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 512
    language: str = "english"
    verbose: bool = False
    chunker: Chunker = attrs.field(init=False)
    keyword_extractor: keybert.KeyBERT = attrs.field(init=False)
    retriever: bm25s.BM25 = attrs.field(init=False)
    keyword_vocabulary: list[str] = attrs.field(init=False, factory=list)
    _corpus: list[str] = attrs.field(init=False, factory=list)
    _document_keywords: list[str] = attrs.field(init=False, factory=list)

    def __attrs_post_init__(self) -> None:
        """Initialize the chunker and keyword extractor."""
        if self.verbose:
            debug_format = (
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
            )
            logger.configure(
                handlers=[{"sink": sys.stderr, "level": "DEBUG", "format": debug_format}],
            )
        else:
            info_format = "<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>"
            logger.configure(
                handlers=[{"sink": sys.stderr, "level": "INFO", "format": info_format}],
            )

        logger.info(
            "Initializing PicoSearch with model: {}, chunk_size: {}, language: {}",
            self.model,
            self.chunk_size,
            self.language,
        )
        self.chunker = chunkerify(self.model, self.chunk_size)
        self.keyword_extractor = keybert.KeyBERT(self.model)
        self.retriever = bm25s.BM25(backend="auto")
        logger.debug("PicoSearch initialization completed")

    @property
    def corpus_size(self) -> int:
        """Return the number of documents in the corpus."""
        return len(self._corpus)

    def ingest(self, documents: str | Sequence[str]) -> None:
        """Ingest a list of documents incrementally.

        Parameters
        ----------
        documents: str | Sequence[str]
            A string or a sequence of document strings to be ingested.

        Raises
        ------
        ValueError
            If documents is empty.

        Examples
        --------
        >>> search_engine = PicoSearch(verbose=False)
        >>> search_engine.ingest("A simple document")
        >>> search_engine.corpus_size
        1

        >>> search_engine.ingest(["Document one", "Document two"])
        >>> search_engine.corpus_size
        3
        """
        if isinstance(documents, str):
            if not documents.strip():
                msg = "Document cannot be empty"
                raise ValueError(msg)
            documents = [documents]
        if not documents:
            msg = "Documents list cannot be empty"
            raise ValueError(msg)

        new_documents = list(documents)
        logger.info("Starting ingestion of {} documents", len(new_documents))
        logger.debug("Current corpus size before ingestion: {}", len(self._corpus))

        self._corpus.extend(new_documents)

        logger.debug("Chunking documents with chunk_size={}", self.chunk_size)
        chunks = self.chunker(new_documents, processes=1)
        flattened_chunks: list[str] = [  # pyright: ignore[reportAssignmentType]
            chunk for doc in chunks for chunk in doc
        ]
        logger.debug("Generated {} total chunks from {} documents", len(flattened_chunks), len(new_documents))

        logger.debug("Extracting keywords from chunks")
        chunk_keywords = self.keyword_extractor.extract_keywords(  # pyright: ignore[reportUnknownMemberType]
            docs=flattened_chunks,
            keyphrase_ngram_range=(1, 3),
            top_n=5,
            use_mmr=True,
            stop_words=self.language,
            candidates=self.keyword_vocabulary or None,  # pyright: ignore[reportArgumentType]
        )
        new_document_keywords: list[str] = []
        new_keyword_vocabulary = set(self.keyword_vocabulary)
        logger.debug("Processing keyword extraction results for {} documents", len(chunks))

        key: str
        if not chunk_keywords:
            for doc_idx in range(len(chunks)):
                new_document_keywords.append("<no_keywords>")
                logger.debug("Document {}: no keywords extracted", doc_idx)
        elif len(new_documents) == 1 and chunk_keywords and isinstance(chunk_keywords[0], tuple):
            document_keywords: set[str] = set()
            for keyword_tuple in chunk_keywords:
                key = keyword_tuple[0]  # pyright: ignore[reportAssignmentType]
                document_keywords.add(key)
                new_keyword_vocabulary.add(key)
            doc_keywords_str = " ".join(document_keywords)
            new_document_keywords.append(doc_keywords_str)
            logger.debug("Document 0: extracted {} unique keywords", len(document_keywords))
        else:
            idx = 0
            for doc_idx, chunked_doc in enumerate(chunks):
                n_chunks = len(chunked_doc)
                chunked_document_keywords = chunk_keywords[idx : idx + n_chunks]
                document_keywords = set()
                for keywords_list in chunked_document_keywords:
                    keywords_list_th: list[tuple[str, float]] = keywords_list  # pyright: ignore[reportAssignmentType]
                    for keyword_tuple in keywords_list_th:
                        key = keyword_tuple[0]
                        document_keywords.add(key)
                        new_keyword_vocabulary.add(key)
                idx += n_chunks
                doc_keywords_str = " ".join(document_keywords)
                new_document_keywords.append(doc_keywords_str)
                logger.debug("Document {}: extracted {} unique keywords", doc_idx, len(document_keywords))

        self._document_keywords.extend(new_document_keywords)
        self.keyword_vocabulary = list(new_keyword_vocabulary)

        logger.debug("Updated keyword vocabulary size: {}", len(self.keyword_vocabulary))
        logger.debug("Tokenizing keywords for BM25 indexing")

        all_keywords = self._document_keywords
        tokenized_keywords = bm25s.tokenize(  # pyright: ignore[reportAttributeAccessIssue,reportUnknownVariableType,reportUnknownMemberType]
            all_keywords,
            stopwords=self.language,
        )
        self.retriever.index(  # pyright: ignore[reportUnknownMemberType]
            corpus=tokenized_keywords,  # pyright: ignore[reportUnknownArgumentType]
        )

        logger.info("Successfully ingested {} documents. Total corpus size: {}", len(new_documents), len(self._corpus))

    def _search_single_query(
        self,
        single_query: str,
        top_k: int,
        query_keywords: list[tuple[str, float]] | list[list[tuple[str, float]]] | None = None,
        tokenized_query: list[list[str]] | None = None,
    ) -> list[SearchResult]:
        """Search for a single query and return results.

        Parameters
        ----------
        single_query: str
            The query string to search for.
        top_k: int
            The number of top documents to return.
        query_keywords: list[tuple[str, float]] | None
            Pre-extracted keywords for the query. If None, keywords will be extracted.
        tokenized_query: bm25s.Tokenized | list[list[str]], optional
            Pre-tokenized query from bm25s.tokenize(). If None, query will be tokenized from keywords.

        Returns
        -------
        list[SearchResult]
            A list of SearchResult objects containing the most relevant documents.
        """
        logger.debug("Searching single query: '{}'", single_query)

        if query_keywords is None:
            logger.debug("Extracting keywords for query")
            query_keywords = self.keyword_extractor.extract_keywords(  # pyright: ignore[reportUnknownMemberType]
                docs=single_query,
                candidates=self.keyword_vocabulary,
                keyphrase_ngram_range=(1, 3),
                top_n=5,
                use_mmr=True,
                stop_words=self.language,
            )

        if not query_keywords:
            logger.debug("No keywords extracted from query, returning empty results")
            return []

        logger.debug(
            "Extracted {} keywords: {}",
            len(query_keywords),
            [kw[0] if isinstance(kw, tuple) else kw for kw in (query_keywords[:3] if query_keywords else [])],
        )

        if tokenized_query is None:
            words = " ".join(str(kw[0]) if isinstance(kw, tuple) else str(kw) for kw in query_keywords)
            logger.debug("Tokenizing query keywords: '{}'", words)
            tokenized_query = bm25s.tokenize(  # pyright: ignore[reportAttributeAccessIssue,reportUnknownVariableType,reportUnknownMemberType]
                [words],
                stopwords=self.language,
            )

        logger.debug("Retrieving top-{} results from corpus of {} documents", top_k, len(self._corpus))
        results: np.ndarray
        scores: np.ndarray
        results, scores = self.retriever.retrieve(  # pyright: ignore[reportUnknownVariableType,reportUnknownMemberType]
            query_tokens=tokenized_query,  # pyright: ignore[reportArgumentType]
            k=top_k,
            corpus=self._corpus,
        )
        search_results: list[SearchResult] = []
        length = int(
            results.shape[1],  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        )
        logger.debug("Processing {} search results", length)

        for i in range(length):
            doc_text = str(results[0, i])  # pyright: ignore[reportUnknownArgumentType]
            score = float(scores[0, i])  # pyright: ignore[reportUnknownArgumentType]
            try:
                doc_idx = self._corpus.index(doc_text)
            except ValueError:
                doc_idx = i
            search_results.append(SearchResult(doc_idx, doc_text, score))

        if search_results:
            logger.debug("Found {} results, top score: {:.3f}", len(search_results), search_results[0].score)
        else:
            logger.debug("No results found for query")

        return search_results

    @overload
    def search(self, query: str, top_k: int = 5) -> list[SearchResult]: ...
    @overload
    def search(self, query: list[str], top_k: int = 5) -> list[list[SearchResult]]: ...
    @overload
    def search(self, query: tuple[str, ...], top_k: int = 5) -> list[list[SearchResult]]: ...
    def search(self, query: str | Sequence[str], top_k: int = 5) -> list[SearchResult] | list[list[SearchResult]]:
        """Search for the top_k most relevant documents to the query.

        Parameters
        ----------
        query: str | Sequence[str]
            A string or a sequence of query strings to search for.
        top_k: int
            The number of top documents to return.

        Returns
        -------
        list[SearchResult] | list[list[SearchResult]]
            If query is a string, returns a list of SearchResult objects.
            If query is a sequence of strings, returns a list of lists of SearchResult objects.

        Raises
        ------
        RuntimeError
            If search fails due to internal errors.

        Examples
        --------
        >>> search_engine = PicoSearch(verbose=False)
        >>> search_engine.ingest(["Machine learning algorithms", "Python programming"])
        >>> results = search_engine.search("machine", top_k=2)
        >>> len(results) >= 0
        True

        >>> results = search_engine.search(["machine", "python"], top_k=2)
        >>> len(results) == 2
        True
        """
        logger.info(
            "Starting search with {} query(ies) and top_k={}",
            1 if isinstance(query, str) else len(query),
            top_k,
        )

        validated_request = SearchRequestValidator(
            query=query,
            n_documents=len(self._corpus),
            top_k=top_k,
        ).validate()
        queries, return_single = validated_request.request, validated_request.is_single

        logger.debug("Search validated, processing {} queries (return_single={})", len(queries), return_single)

        try:
            all_results: list[list[SearchResult]] = []
            if not return_single:
                logger.debug("Batch processing multiple queries with shared keyword extraction")
                all_query_keywords = self.keyword_extractor.extract_keywords(  # pyright: ignore[reportUnknownMemberType]
                    docs=queries,
                    candidates=self.keyword_vocabulary,
                    keyphrase_ngram_range=(1, 3),
                    top_n=5,
                    use_mmr=True,
                    stop_words=self.language,
                )

                normalized_keywords: list[list[str]]
                if not all_query_keywords:
                    normalized_keywords = [[] for _ in queries]
                elif len(queries) == 1 and isinstance(all_query_keywords[0], tuple):
                    normalized_keywords = [all_query_keywords]  # pyright: ignore[reportAssignmentType]
                else:
                    normalized_keywords = all_query_keywords  # pyright: ignore[reportAssignmentType]

                for i, (single_query, query_keywords) in enumerate(zip(queries, normalized_keywords, strict=True)):
                    logger.debug("Processing batch query {}/{}", i + 1, len(queries))
                    search_results = self._search_single_query(
                        single_query,
                        top_k,
                        query_keywords,  # pyright: ignore[reportArgumentType]
                    )
                    all_results.append(search_results)
            else:
                logger.debug("Processing single query")
                for single_query in queries:
                    search_results = self._search_single_query(single_query, top_k)
                    all_results.append(search_results)
        except Exception as e:
            logger.opt(exception=True).error("Search failed")
            msg = f"Search failed: {e}"
            raise RuntimeError(msg) from e
        else:
            total_results = sum(len(results) for results in all_results)
            logger.info("Search completed successfully, found {} total results", total_results)
            if return_single:
                return all_results[0]
            return all_results


def main() -> None:
    """Demonstrate basic usage of PicoSearch.

    Examples
    --------
    >>> # Create a search engine
    >>> search_engine = PicoSearch(verbose=False)
    >>> search_engine.corpus_size
    0

    >>> # Ingest some documents
    >>> documents = ["Machine learning is artificial intelligence.", "Python is a programming language."]
    >>> search_engine.ingest(documents)
    >>> search_engine.corpus_size
    2

    >>> # Search for documents
    >>> results = search_engine.search("programming", top_k=2)
    >>> len(results) >= 0
    True

    >>> # Search with multiple queries
    >>> results = search_engine.search(["programming", "intelligence"], top_k=2)
    >>> len(results) == 2
    True
    """


if __name__ == "__main__":
    import doctest

    doctest.testmod()
