"""Test error conditions and validation for PicoSearch."""

import pytest

from src.picosearch import PicoSearch
from src.picosearch.schemas import SearchRequestValidator


class TestInputValidation:
    """Test input validation and error conditions."""

    def test_ingest_empty_string_error(self) -> None:
        """Test that empty string ingestion raises ValueError."""
        search_engine = PicoSearch(verbose=False)

        with pytest.raises(ValueError, match="Document cannot be empty"):
            search_engine.ingest("")

        with pytest.raises(ValueError, match="Document cannot be empty"):
            search_engine.ingest("   ")

        with pytest.raises(ValueError, match="Document cannot be empty"):
            search_engine.ingest("\t\n\r ")

    def test_ingest_empty_list_error(self) -> None:
        """Test that empty list ingestion raises ValueError."""
        search_engine = PicoSearch(verbose=False)

        with pytest.raises(ValueError, match="Documents list cannot be empty"):
            search_engine.ingest([])

    def test_ingest_list_with_empty_strings_error(self) -> None:
        """Test that list containing empty strings raises ValueError."""
        PicoSearch(verbose=False)

        # TODO(ai-assistant): This test needs implementation
        # The current code doesn't validate individual documents in a list

    def test_search_before_ingestion_error(self) -> None:
        """Test that searching before ingestion raises RuntimeError."""
        search_engine = PicoSearch(verbose=False)

        with pytest.raises(RuntimeError, match="No documents have been ingested"):
            search_engine.search("test query")

    def test_search_top_k_exceeds_corpus_error(self) -> None:
        """Test that top_k larger than corpus raises ValueError."""
        search_engine = PicoSearch(verbose=False)
        search_engine.ingest(["Doc 1", "Doc 2"])

        with pytest.raises(ValueError, match="top_k .* cannot be greater than"):
            search_engine.search("test", top_k=5)

    def test_search_top_k_negative_error(self) -> None:
        """Test that negative top_k raises appropriate error."""
        search_engine = PicoSearch(verbose=False)
        search_engine.ingest(["Doc 1", "Doc 2"])

        # TODO(ai-assistant): Implement test for negative top_k validation
        # Need to check if the validator handles negative values

    def test_search_top_k_zero_behavior(self) -> None:
        """Test behavior when top_k is zero."""
        search_engine = PicoSearch(verbose=False)
        search_engine.ingest(["Doc 1", "Doc 2"])

        # TODO(ai-assistant): Implement test for top_k=0
        # Need to determine expected behavior (empty results or error)


class TestSearchRequestValidator:
    """Test the SearchRequestValidator directly."""

    def test_empty_string_query_validation(self) -> None:
        """Test that empty string query raises ValueError."""
        with pytest.raises(ValueError, match="Query cannot be empty"):
            SearchRequestValidator(query="", n_documents=5)

        with pytest.raises(ValueError, match="Query cannot be empty"):
            SearchRequestValidator(query="   ", n_documents=5)

    def test_empty_list_query_validation(self) -> None:
        """Test that empty list query raises ValueError."""
        with pytest.raises(ValueError, match="Query sequence cannot be empty"):
            SearchRequestValidator(query=[], n_documents=5)

    def test_list_with_empty_string_validation(self) -> None:
        """Test that list containing empty strings raises ValueError."""
        with pytest.raises(ValueError, match="Query at index 0 cannot be empty"):
            SearchRequestValidator(query=[""], n_documents=5)

        with pytest.raises(ValueError, match="Query at index 1 cannot be empty"):
            SearchRequestValidator(query=["valid query", ""], n_documents=5)

        with pytest.raises(ValueError, match="Query at index 1 cannot be empty"):
            SearchRequestValidator(query=["valid query", "   "], n_documents=5)

    def test_top_k_exceeds_documents_validation(self) -> None:
        """Test that top_k > n_documents raises ValueError."""
        with pytest.raises(ValueError, match="top_k .* cannot be greater than"):
            SearchRequestValidator(query="test", n_documents=3, top_k=5)

    def test_no_documents_validation(self) -> None:
        """Test that n_documents=0 raises RuntimeError during validate()."""
        validator = SearchRequestValidator(query="test", n_documents=0, top_k=0)

        with pytest.raises(RuntimeError, match="No documents have been ingested"):
            validator.validate()

    def test_valid_single_query_validation(self) -> None:
        """Test successful validation of single query."""
        validator = SearchRequestValidator(query="test query", n_documents=5, top_k=3)
        validated_request = validator.validate()
        queries, return_single = validated_request.request, validated_request.is_single

        assert queries == ["test query"]
        assert return_single is True

    def test_valid_multiple_query_validation(self) -> None:
        """Test successful validation of multiple queries."""
        query_list = ["query 1", "query 2", "query 3"]
        validator = SearchRequestValidator(query=query_list, n_documents=5, top_k=3)
        validated_request = validator.validate()
        queries, return_single = validated_request.request, validated_request.is_single

        assert queries == query_list
        assert return_single is False

    def test_tuple_query_validation(self) -> None:
        """Test validation with tuple query input."""
        query_tuple = ("query 1", "query 2")
        validator = SearchRequestValidator(query=query_tuple, n_documents=5, top_k=2)
        validated_request = validator.validate()
        queries, return_single = validated_request.request, validated_request.is_single

        assert queries == list(query_tuple)
        assert return_single is False


class TestBoundaryConditions:
    """Test boundary conditions and edge cases."""

    def test_single_character_document(self) -> None:
        """Test ingesting single character documents."""
        search_engine = PicoSearch(verbose=False)

        search_engine.ingest("A")
        assert search_engine.corpus_size == 1

        results = search_engine.search("A", top_k=1)
        assert isinstance(results, list)

    def test_very_large_corpus(self) -> None:
        """Test behavior with large number of documents."""
        search_engine = PicoSearch(verbose=False)

        documents = [f"Document number {i} about topic {i % 10}" for i in range(100)]
        search_engine.ingest(documents)

        assert search_engine.corpus_size == 100

        results = search_engine.search("topic", top_k=10)
        assert len(results) <= 10

    def test_unicode_and_special_characters(self) -> None:
        """Test handling of unicode and special characters."""
        search_engine = PicoSearch(verbose=False)

        documents = [
            "Document with émojis 🚀🎉 and accénts",
            "Mathematical symbols: ∑∫∆√π",
            "Chinese characters: 人工智能机器学习",
            "Arabic text: الذكاء الاصطناعي",
            "Mixed: Hello 世界 🌍 café naïve résumé",
        ]

        search_engine.ingest(documents)
        assert search_engine.corpus_size == 5

        results = search_engine.search("émojis", top_k=5)
        assert isinstance(results, list)

    def test_very_long_single_document(self) -> None:
        """Test ingesting a very long single document."""
        search_engine = PicoSearch(verbose=False)
        long_text = "This is a very long document. " * 1000  # ~30k characters
        search_engine.ingest(long_text)

        assert search_engine.corpus_size == 1

        results = search_engine.search("long document", top_k=1)
        assert len(results) <= 1

    def test_maximum_top_k_equals_corpus_size(self) -> None:
        """Test that top_k equal to corpus size works correctly."""
        search_engine = PicoSearch(verbose=False)

        documents = ["Doc 1", "Doc 2", "Doc 3"]
        search_engine.ingest(documents)

        results = search_engine.search("Doc", top_k=3)
        assert len(results) <= 3

    def test_top_k_one(self) -> None:
        """Test search with top_k=1."""
        search_engine = PicoSearch(verbose=False)
        search_engine.ingest(["Doc 1", "Doc 2", "Doc 3"])

        results = search_engine.search("Doc", top_k=1)
        assert len(results) <= 1
