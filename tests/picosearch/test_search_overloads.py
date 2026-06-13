"""Test search method overloads and return types for PicoSearch."""

import pytest

from src.picosearch import PicoSearch
from src.picosearch.schemas import SearchResult


class TestSearchMethodOverloads:
    """Test all search method overloads and their return types."""

    @pytest.fixture
    def search_engine(self) -> PicoSearch:
        """Fixture providing a search engine with test documents.

        Returns
        -------
        PicoSearch
            Search engine instance with ingested documents.
        """
        engine = PicoSearch(verbose=False)
        documents = [
            "Machine learning and artificial intelligence",
            "Python programming language for data science",
            "Natural language processing with transformers",
            "Deep learning neural networks and optimization",
            "Computer vision and image recognition systems",
        ]
        engine.ingest(documents)
        return engine

    def test_search_single_string_overload(self, search_engine: PicoSearch) -> None:
        """Test search with single string returns list[SearchResult]."""
        query = "machine learning"
        results = search_engine.search(query, top_k=3)

        # Check return type
        assert isinstance(results, list)
        assert all(isinstance(result, SearchResult) for result in results)
        assert len(results) <= 3

        # Verify it's not a nested list
        assert not any(isinstance(item, list) for item in results)

    def test_search_list_strings_overload(self, search_engine: PicoSearch) -> None:
        """Test search with list of strings returns list[list[SearchResult]]."""
        queries = ["machine learning", "python programming", "neural networks"]
        results = search_engine.search(queries, top_k=2)

        # Check return type structure
        assert isinstance(results, list)
        assert len(results) == 3  # One result list per query

        # Each item should be a list of SearchResult objects
        for query_results in results:
            assert isinstance(query_results, list)
            assert len(query_results) <= 2
            assert all(isinstance(result, SearchResult) for result in query_results)

    def test_search_tuple_strings_overload(self, search_engine: PicoSearch) -> None:
        """Test search with tuple of strings returns list[list[SearchResult]]."""
        queries = ("computer vision", "deep learning")
        results = search_engine.search(queries, top_k=2)

        # Check return type structure
        assert isinstance(results, list)
        assert len(results) == 2  # One result list per query

        # Each item should be a list of SearchResult objects
        for query_results in results:
            assert isinstance(query_results, list)
            assert len(query_results) <= 2
            assert all(isinstance(result, SearchResult) for result in query_results)

    def test_search_empty_list_overload(self, search_engine: PicoSearch) -> None:
        """Test search with empty list raises appropriate error."""
        with pytest.raises(ValueError, match="Query sequence cannot be empty"):
            search_engine.search([], top_k=2)

    def test_search_single_item_list_overload(self, search_engine: PicoSearch) -> None:
        """Test search with single-item list returns list[list[SearchResult]]."""
        queries = ["machine learning"]  # Single item in list
        results = search_engine.search(queries, top_k=2)

        # Should still return nested structure for consistency
        assert isinstance(results, list)
        assert len(results) == 1
        assert isinstance(results[0], list)
        assert all(isinstance(result, SearchResult) for result in results[0])

    def test_search_return_type_consistency(self, search_engine: PicoSearch) -> None:
        """Test that return types are consistent across different input types."""
        # Single string
        single_results = search_engine.search("test", top_k=2)

        # List with one string
        list_results = search_engine.search(["test"], top_k=2)

        # Tuple with one string
        tuple_results = search_engine.search(("test",), top_k=2)

        # Single string should return flat list
        assert isinstance(single_results, list)
        assert all(isinstance(r, SearchResult) for r in single_results)

        # List and tuple should return nested structure
        assert isinstance(list_results, list)
        assert len(list_results) == 1
        assert isinstance(list_results[0], list)

        assert isinstance(tuple_results, list)
        assert len(tuple_results) == 1
        assert isinstance(tuple_results[0], list)

    def test_search_result_content_structure(self, search_engine: PicoSearch) -> None:
        """Test that SearchResult objects have correct structure regardless of input type."""
        # Test single query
        single_results = search_engine.search("machine", top_k=1)
        if single_results:
            result = single_results[0]
            assert hasattr(result, "document_index")
            assert hasattr(result, "document_text")
            assert hasattr(result, "score")
            assert isinstance(result.document_index, int)
            assert isinstance(result.document_text, str)
            assert isinstance(result.score, float)

        # Test multiple queries
        multi_results = search_engine.search(["machine", "python"], top_k=1)
        for query_results in multi_results:
            for result in query_results:
                assert hasattr(result, "document_index")
                assert hasattr(result, "document_text")
                assert hasattr(result, "score")
                assert isinstance(result.document_index, int)
                assert isinstance(result.document_text, str)
                assert isinstance(result.score, float)

    def test_search_with_various_sequence_types(self, search_engine: PicoSearch) -> None:
        """Test search works with various sequence types."""
        query_content = ["machine learning", "python programming"]

        # Test with list
        list_results = search_engine.search(query_content, top_k=2)
        assert len(list_results) == 2

        # Test with tuple
        tuple_results = search_engine.search(tuple(query_content), top_k=2)
        assert len(tuple_results) == 2

        # Results should have same structure
        assert type(list_results) is type(tuple_results)
        assert len(list_results) == len(tuple_results)

    def test_search_top_k_parameter_consistency(self, search_engine: PicoSearch) -> None:
        """Test that top_k parameter works consistently across overloads."""
        # Single query
        single_results = search_engine.search("test", top_k=1)
        assert len(single_results) <= 1

        single_results_more = search_engine.search("test", top_k=3)
        assert len(single_results_more) <= 3

        # Multiple queries
        multi_results = search_engine.search(["test1", "test2"], top_k=1)
        for query_results in multi_results:
            assert len(query_results) <= 1

        multi_results_more = search_engine.search(["test1", "test2"], top_k=3)
        for query_results in multi_results_more:
            assert len(query_results) <= 3


class TestSearchResultOrdering:
    """Test that search results are properly ordered regardless of input type."""

    @pytest.fixture
    def search_engine(self) -> PicoSearch:
        """Fixture with documents for testing ordering.

        Returns
        -------
        PicoSearch
            Search engine instance with ingested documents.
        """
        engine = PicoSearch(verbose=False)
        documents = [
            "Python is a programming language",
            "Java is also a programming language",
            "C++ is a programming language too",
            "Machine learning uses programming languages",
            "Data science requires programming skills",
        ]
        engine.ingest(documents)
        return engine

    def test_single_query_results_ordered_by_score(self, search_engine: PicoSearch) -> None:
        """Test that single query results are ordered by score (descending)."""
        results = search_engine.search("programming language", top_k=5)

        if len(results) > 1:
            scores = [result.score for result in results]
            assert scores == sorted(scores, reverse=True), "Results should be ordered by score (descending)"

    def test_multiple_query_results_ordered_by_score(self, search_engine: PicoSearch) -> None:
        """Test that each query's results are ordered by score (descending)."""
        results = search_engine.search(["programming language", "machine learning"], top_k=3)

        for query_results in results:
            if len(query_results) > 1:
                scores = [result.score for result in query_results]
                assert scores == sorted(scores, reverse=True), "Each query's results should be ordered by score"

    def test_score_values_are_meaningful(self, search_engine: PicoSearch) -> None:
        """Test that score values are positive and meaningful."""
        results = search_engine.search("programming", top_k=3)

        for result in results:
            assert result.score >= 0, "Scores should be non-negative"
            assert isinstance(result.score, float), "Scores should be float type"


class TestEdgeCasesForOverloads:
    """Test edge cases specific to method overloads."""

    def test_search_with_duplicate_queries(self) -> None:
        """Test search behavior with duplicate queries in list."""
        search_engine = PicoSearch(verbose=False)
        search_engine.ingest(["Document about cats", "Document about dogs"])

        # Duplicate queries
        results = search_engine.search(["cats", "cats", "dogs"], top_k=2)

        assert len(results) == 3  # Should process all queries, even duplicates
        assert all(isinstance(qr, list) for qr in results)

    def test_search_mixed_relevant_irrelevant_queries(self) -> None:
        """Test search with mix of relevant and irrelevant queries."""
        search_engine = PicoSearch(verbose=False)
        search_engine.ingest(["Python programming", "Java development"])

        queries = ["Python", "xyz123nonexistent", "Java"]
        results = search_engine.search(queries, top_k=2)

        assert len(results) == 3
        # Some queries might return empty results, but structure should be consistent
        assert all(isinstance(qr, list) for qr in results)

    def test_search_very_long_query_list(self) -> None:
        """Test search with a very long list of queries."""
        search_engine = PicoSearch(verbose=False)
        search_engine.ingest([f"Document {i}" for i in range(10)])

        # Create many queries
        queries = [f"Document {i}" for i in range(20)]  # More queries than documents
        results = search_engine.search(queries, top_k=2)

        assert len(results) == 20  # Should handle all queries
        assert all(isinstance(qr, list) for qr in results)
