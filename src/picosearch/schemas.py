"""Schemas for input-output data structures."""

from collections.abc import Sequence

import attrs


@attrs.define()
class SearchResult:
    """A search result."""

    document_index: int
    document_text: str
    score: float


@attrs.define()
class ValidatedRequest:
    """A validated request."""

    request: list[str]
    is_single: bool


@attrs.define()
class SearchRequestValidator:
    """Internal validator for search requests."""

    query: str | Sequence[str] = attrs.field()
    n_documents: int = attrs.field(validator=[attrs.validators.instance_of(int), attrs.validators.ge(0)])
    top_k: int = attrs.field(default=5)

    def __attrs_post_init__(self) -> None:
        """Validate fields after initialization."""
        self._validate_query()
        self._validate_top_k()

    def _validate_query(self) -> None:
        """Validate that query is not empty.

        Raises
        ------
        ValueError
            If query is empty or contains empty strings.
        """
        if isinstance(self.query, str):
            if not self.query.strip():
                msg = "Query cannot be empty"
                raise ValueError(msg)
        else:
            if not self.query:
                msg = "Query sequence cannot be empty"
                raise ValueError(msg)
            for i, q in enumerate(self.query):
                if not q.strip():
                    msg = f"Query at index {i} cannot be empty"
                    raise ValueError(msg)

    def _validate_top_k(self) -> None:
        """Validate that top_k is valid.

        Raises
        ------
        ValueError
            If top_k is not positive or exceeds the number of documents.
        """
        if self.n_documents > 0 and self.top_k > self.n_documents:
            msg = f"top_k ({self.top_k}) cannot be greater than the number of ingested documents ({self.n_documents})"
            raise ValueError(msg)

    def validate(self) -> ValidatedRequest:
        """Validate the search request and return a ValidatedRequest object.

        Returns
        -------
        ValidatedRequest
            A validated request containing the list of query strings and a boolean indicating
            if the original input was a single string.

        Raises
        ------
        RuntimeError
            If no documents have been ingested.

        Examples
        --------
        >>> validator = SearchRequestValidator(query="test query", n_documents=5, top_k=3)
        >>> validated_request = validator.validate()
        >>> validated_request.request == ["test query"]
        >>> validated_request.is_single == True
        >>> validator = SearchRequestValidator(query=["test query 1", "test query 2"], n_documents=5, top_k=3)
        >>> validated_request = validator.validate()
        >>> validated_request.request == ["test query 1", "test query 2"]
        >>> validated_request.is_single == False
        True
        """
        if self.n_documents == 0:
            msg = "No documents have been ingested. Call ingest() first."
            raise RuntimeError(msg)

        if isinstance(self.query, str):
            return ValidatedRequest(request=[self.query], is_single=True)

        return ValidatedRequest(request=list(self.query), is_single=False)


if __name__ == "__main__":
    import doctest

    doctest.testmod()
