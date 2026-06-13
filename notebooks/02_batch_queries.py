import marimo

__generated_with = "0.21.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from src.picosearch import PicoSearch

    return PicoSearch, mo


@app.cell
def _(mo):
    mo.md(
        """
    # Batch queries playground

    This notebook demonstrates batch query search with interactive controls.

    - Edit documents and queries directly
    - Optionally upload files for documents and queries
    - Inspect top hit per query and flattened result rows
    """,
    )


@app.cell
def _(mo):
    default_documents_text = """Our API supports API keys, OAuth tokens, and per-project rate limits.
The billing dashboard shows invoices, payment methods, and monthly usage totals.
Search analytics include top queries, click-through rate, and zero-result searches.
Team admins can invite members, manage roles, and review audit events.
Webhooks notify your application when indexing jobs finish or fail."""
    default_queries_text = """How do I authenticate with the API?
Where can I see search analytics?
How are failed indexing jobs reported?"""

    documents_text = mo.ui.text_area(
        value=default_documents_text,
        label="Documents (one per line)",
        rows=8,
    )
    queries_text = mo.ui.text_area(
        value=default_queries_text,
        label="Queries (one per line)",
        rows=5,
    )
    top_k_input = mo.ui.slider(start=1, stop=10, value=2, label="Top K")
    use_uploaded_documents = mo.ui.switch(value=False, label="Use uploaded documents file")
    uploaded_documents_file = mo.ui.file(
        filetypes=[".txt", ".md"],
        multiple=False,
        kind="area",
        label="Optional: Upload documents file",
    )
    use_uploaded_queries = mo.ui.switch(value=False, label="Use uploaded queries file")
    uploaded_queries_file = mo.ui.file(
        filetypes=[".txt", ".md"],
        multiple=False,
        kind="area",
        label="Optional: Upload queries file",
    )

    return (
        documents_text,
        queries_text,
        top_k_input,
        uploaded_documents_file,
        uploaded_queries_file,
        use_uploaded_documents,
        use_uploaded_queries,
    )


@app.cell
def _(
    documents_text,
    mo,
    queries_text,
    top_k_input,
    uploaded_documents_file,
    uploaded_queries_file,
    use_uploaded_documents,
    use_uploaded_queries,
):
    mo.md("## Controls")
    mo.vstack(
        [
            documents_text,
            queries_text,
            mo.hstack([top_k_input], justify="start"),
            use_uploaded_documents,
            uploaded_documents_file,
            use_uploaded_queries,
            uploaded_queries_file,
        ],
        justify="start",
    )


@app.cell
def _(documents_text, uploaded_documents_file, use_uploaded_documents):
    documents_from_text_area = [line.strip() for line in documents_text.value.splitlines() if line.strip()]
    document_file_contents = uploaded_documents_file.contents()

    if use_uploaded_documents.value and document_file_contents:
        document_file_text = document_file_contents.decode("utf-8", errors="ignore")
        documents = [line.strip() for line in document_file_text.splitlines() if line.strip()]
        document_source = "uploaded file"
    else:
        documents = documents_from_text_area
        document_source = "text area"

    return document_source, documents


@app.cell
def _(queries_text, uploaded_queries_file, use_uploaded_queries):
    queries_from_text_area = [line.strip() for line in queries_text.value.splitlines() if line.strip()]
    query_file_contents = uploaded_queries_file.contents()

    if use_uploaded_queries.value and query_file_contents:
        query_file_text = query_file_contents.decode("utf-8", errors="ignore")
        queries = [line.strip() for line in query_file_text.splitlines() if line.strip()]
        query_source = "uploaded file"
    else:
        queries = queries_from_text_area
        query_source = "text area"

    return queries, query_source


@app.cell
def _(PicoSearch, documents, queries, top_k_input):
    search_engine = None
    batch_results = []
    run_message = ""

    if not documents:
        run_message = "Add at least one document."
    elif not queries:
        run_message = "Add at least one query."
    else:
        search_engine = PicoSearch(verbose=False)
        search_engine.ingest(documents)

        top_k = min(top_k_input.value, search_engine.corpus_size)
        batch_results = search_engine.search(queries, top_k=top_k)

    return search_engine, batch_results, run_message


@app.cell
def _(mo, run_message):
    if run_message:
        mo.md(f"### Status\n\n{run_message}")


@app.cell
def _(batch_results, document_source, query_source, queries):
    flattened_rows = [
        {
            "query": query,
            "rank": rank,
            "document_index": result.document_index,
            "score": round(result.score, 3),
            "document_text": result.document_text,
        }
        for query, query_results in zip(queries, batch_results, strict=True)
        for rank, result in enumerate(query_results, start=1)
    ]

    top_hit_per_query = [
        {
            "query": query,
            "top_match": query_results[0].document_text if query_results else "No matches",
            "top_score": round(query_results[0].score, 3) if query_results else None,
        }
        for query, query_results in zip(queries, batch_results, strict=True)
    ]

    source_summary = {
        "documents_source": document_source,
        "queries_source": query_source,
        "n_queries": len(queries),
    }

    return flattened_rows, source_summary, top_hit_per_query


@app.cell
def _(mo):
    mo.md("""
    ## One top hit per query
    """)


@app.cell
def _(mo, source_summary, top_hit_per_query):
    mo.vstack([source_summary, top_hit_per_query], justify="start")


@app.cell
def _(mo):
    mo.md("""
    ## Full result structure

    The table below is flattened for readability, but the original return value is:

    `list[list[SearchResult]]`
    """)


@app.cell
def _(flattened_rows):
    flattened_rows


if __name__ == "__main__":
    app.run()
