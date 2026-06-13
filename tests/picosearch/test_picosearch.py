"""Comprehensive pytest test suite for PicoSearch."""

import pytest

from src.picosearch import PicoSearch
from src.picosearch.schemas import SearchResult


class TestPicoSearchInitialization:
    """Test PicoSearch initialization and configuration."""

    def test_default_initialization(self) -> None:
        """Test PicoSearch with default parameters."""
        search_engine = PicoSearch()
        assert search_engine.model == "sentence-transformers/all-MiniLM-L6-v2"
        assert search_engine.chunk_size == 512
        assert search_engine.language == "english"
        assert search_engine.verbose is False
        assert search_engine.corpus_size == 0
        assert search_engine.keyword_vocabulary == []

    def test_custom_initialization(self) -> None:
        """Test PicoSearch with custom parameters."""
        search_engine = PicoSearch(
            model="cointegrated/rubert-tiny",
            chunk_size=256,
            language="spanish",
            verbose=True,
        )
        assert search_engine.model == "cointegrated/rubert-tiny"
        assert search_engine.chunk_size == 256
        assert search_engine.language == "spanish"
        assert search_engine.verbose is True

    def test_corpus_size_property(self) -> None:
        """Test corpus_size property returns correct count."""
        search_engine = PicoSearch(verbose=False)
        assert search_engine.corpus_size == 0

        search_engine.ingest("Document 1")
        assert search_engine.corpus_size == 1

        search_engine.ingest(["Document 2", "Document 3"])
        assert search_engine.corpus_size == 3


class TestPicoSearchIngestion:
    """Test document ingestion functionality."""

    def test_ingest_single_string(self) -> None:
        """Test ingesting a single document string."""
        search_engine = PicoSearch(verbose=False)
        document = "This is a test document about machine learning."

        search_engine.ingest(document)
        assert search_engine.corpus_size == 1

    def test_ingest_multiple_documents(self) -> None:
        """Test ingesting multiple documents."""
        search_engine = PicoSearch(verbose=False)
        documents = [
            "Machine learning is a subset of AI.",
            "Python is a programming language.",
            "Data science combines statistics and programming.",
        ]

        search_engine.ingest(documents)
        assert search_engine.corpus_size == 3

    def test_ingest_incremental(self) -> None:
        """Test incremental document ingestion."""
        search_engine = PicoSearch(verbose=False)

        search_engine.ingest("First document")
        assert search_engine.corpus_size == 1

        search_engine.ingest(["Second document", "Third document"])
        assert search_engine.corpus_size == 3

        search_engine.ingest("Fourth document")
        assert search_engine.corpus_size == 4

    def test_ingest_empty_string_raises_error(self) -> None:
        """Test that ingesting empty string raises ValueError."""
        search_engine = PicoSearch(verbose=False)

        with pytest.raises(ValueError, match="Document cannot be empty"):
            search_engine.ingest("")

        with pytest.raises(ValueError, match="Document cannot be empty"):
            search_engine.ingest("   ")  # whitespace only

    def test_ingest_empty_list_raises_error(self) -> None:
        """Test that ingesting empty list raises ValueError."""
        search_engine = PicoSearch(verbose=False)

        with pytest.raises(ValueError, match="Documents list cannot be empty"):
            search_engine.ingest([])

    def test_keyword_vocabulary_updates(self) -> None:
        """Test that keyword vocabulary gets updated after ingestion."""
        search_engine = PicoSearch(verbose=False)

        # Initially empty
        assert len(search_engine.keyword_vocabulary) == 0

        # After ingestion, should have keywords
        search_engine.ingest("Machine learning algorithms for data science")
        assert len(search_engine.keyword_vocabulary) > 0


class TestPicoSearchSearch:
    """Test search functionality."""

    @pytest.fixture
    def populated_search_engine(self) -> PicoSearch:
        """Fixture providing a search engine with test documents.

        Returns
        -------
        PicoSearch
            An instance of PicoSearch with ingested documents.
        """
        search_engine = PicoSearch(verbose=False)
        documents = [
            "Machine learning is a subset of artificial intelligence.",
            "Python is a powerful programming language for data science.",
            "Natural language processing helps computers understand text.",
            "Deep learning uses neural networks with multiple layers.",
            "Data visualization makes complex information easy to understand.",
        ]
        search_engine.ingest(documents)
        return search_engine

    def test_search_single_query(self, populated_search_engine: PicoSearch) -> None:
        """Test searching with a single query string."""
        results = populated_search_engine.search("machine learning", top_k=3)

        assert isinstance(results, list)
        assert len(results) <= 3
        assert all(isinstance(result, SearchResult) for result in results)
        assert all(hasattr(result, "document_index") for result in results)
        assert all(hasattr(result, "document_text") for result in results)
        assert all(hasattr(result, "score") for result in results)

    def test_search_multiple_queries(self, populated_search_engine: PicoSearch) -> None:
        """Test searching with multiple query strings."""
        queries = ["machine learning", "python programming"]
        results = populated_search_engine.search(queries, top_k=2)

        assert isinstance(results, list)
        assert len(results) == 2  # One result list per query
        assert all(isinstance(query_results, list) for query_results in results)

    def test_search_with_tuple_queries(self, populated_search_engine: PicoSearch) -> None:
        """Test searching with tuple of query strings."""
        queries = ("machine learning", "python programming")
        results = populated_search_engine.search(queries, top_k=2)

        assert isinstance(results, list)
        assert len(results) == 2

    def test_search_no_documents_raises_error(self) -> None:
        """Test that searching without ingested documents raises RuntimeError."""
        search_engine = PicoSearch(verbose=False)

        with pytest.raises(RuntimeError, match="No documents have been ingested"):
            search_engine.search("test query")

    def test_search_top_k_larger_than_corpus(self, populated_search_engine: PicoSearch) -> None:
        """Test that top_k larger than corpus size raises ValueError."""
        with pytest.raises(ValueError, match="top_k .* cannot be greater than"):
            populated_search_engine.search("test", top_k=10)

    def test_search_results_ordering(self, populated_search_engine: PicoSearch) -> None:
        """Test that search results are ordered by score (descending)."""
        results = populated_search_engine.search("machine learning", top_k=3)

        if len(results) > 1:
            scores = [result.score for result in results]
            assert scores == sorted(scores, reverse=True)

    def test_search_empty_query_validation(
        self,
        populated_search_engine: PicoSearch,  # pyright: ignore[reportUnusedParameter]
    ) -> None:
        """Test that empty query raises ValueError."""
        # TODO(ai-assistant): Implement test for empty query validation
        # Currently the validation happens in SearchRequestValidator


class TestSearchResult:
    """Test SearchResult data structure."""

    def test_search_result_creation(self) -> None:
        """Test creating SearchResult instances."""
        result = SearchResult(
            document_index=0,
            document_text="Test document",
            score=0.85,
        )

        assert result.document_index == 0
        assert result.document_text == "Test document"
        assert result.score == 0.85

    def test_search_result_attributes(self) -> None:
        """Test SearchResult has expected attributes."""
        result = SearchResult(1, "Another document", 0.72)

        assert hasattr(result, "document_index")
        assert hasattr(result, "document_text")
        assert hasattr(result, "score")


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_very_short_documents(self) -> None:
        """Test ingesting very short documents."""
        search_engine = PicoSearch(verbose=False)

        # Single character
        search_engine.ingest("A")
        assert search_engine.corpus_size == 1

        # Single word
        search_engine.ingest("Test")
        assert search_engine.corpus_size == 2

    def test_very_long_documents(self) -> None:
        """Test ingesting very long documents."""
        search_engine = PicoSearch(verbose=False)

        # Create a long document
        long_doc = "This is a test sentence. " * 1000
        search_engine.ingest(long_doc)
        assert search_engine.corpus_size == 1

    def test_documents_with_special_characters(self) -> None:
        """Test documents with special characters and unicode."""
        search_engine = PicoSearch(verbose=False)

        documents = [
            "Document with émoji: 🤖 and ñ characters",
            "Mathematical symbols: α, β, γ, ∑, ∫",  # noqa: RUF001
            "Punctuation test: !@#$%^&*()_+-=[]{}|;':\",./<>?",
        ]

        search_engine.ingest(documents)
        assert search_engine.corpus_size == 3

        # Should be able to search these documents
        results = search_engine.search("émoji", top_k=3)
        assert isinstance(results, list)

    def test_search_with_top_k_zero(self) -> None:
        """Test search with top_k=0."""
        # TODO(ai-assistant): Implement test for top_k=0 edge case
        # Need to check if this is a valid use case or should raise error

    def test_search_with_top_k_one(self) -> None:
        """Test search with top_k=1."""
        search_engine = PicoSearch(verbose=False)
        search_engine.ingest(["Doc 1", "Doc 2", "Doc 3"])

        results = search_engine.search("test", top_k=1)
        assert len(results) <= 1


class TestIntegration:
    """Integration tests combining multiple features."""

    def test_full_workflow(self) -> None:
        """Test complete workflow from initialization to search."""
        # Initialize
        search_engine = PicoSearch(chunk_size=256, verbose=False)

        # Ingest documents
        documents = [
            "Artificial intelligence and machine learning are transforming technology.",
            "Python programming is essential for data science and AI development.",
            "Natural language processing enables human-computer interaction.",
            "Deep learning models require large datasets for training.",
            "Computer vision applications use neural networks for image recognition.",
        ]
        search_engine.ingest(documents)

        # Search and validate results
        results = search_engine.search("artificial intelligence", top_k=3)
        assert len(results) <= 3
        assert all(isinstance(r, SearchResult) for r in results)

        # Multi-query search
        queries = ["python programming", "neural networks"]
        multi_results = search_engine.search(queries, top_k=2)
        assert len(multi_results) == 2
        assert all(len(qr) <= 2 for qr in multi_results)

    def test_incremental_ingestion_and_search(self) -> None:
        """Test that search works correctly after incremental ingestion."""
        search_engine = PicoSearch(verbose=False)

        # First batch
        search_engine.ingest(["Document about cats", "Document about dogs"])
        search_engine.search("animals", top_k=2)

        # Second batch
        search_engine.ingest(["Document about birds", "Document about fish"])
        results2 = search_engine.search("animals", top_k=4)

        # Should be able to search all documents
        assert search_engine.corpus_size == 4
        assert len(results2) <= 4
